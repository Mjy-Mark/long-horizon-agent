import json
import unittest
from copy import deepcopy

from workbench_react_planner_agent import ReactPlannerController


EVENT = {
    "event_id": "001",
    "event_name": "Morning Meeting",
    "participant_email": "a@example.com",
    "event_start": "2023-11-30 09:30:00",
    "duration": "60",
}
INITIAL_EMAIL = {
    "email_id": "00000001",
    "sender/recipient": "old@example.com",
    "subject": "Old subject",
    "body": "Old body",
}


TASK = (
    "Can you send an email to attendees of the first event on November 30? "
    "Title it with the event name and tell them 'Remember to attend this event.'"
)
PLAN = {
    "target_date": "2023-11-30",
    "event_selection": "earliest_start",
    "subject_source": "event_name",
    "email_body": "Remember to attend this event.",
    "subgoals": ["Find the first event", "Send one reminder"],
}


class FakeMailbox:
    def __init__(self):
        self.emails = [deepcopy(INITIAL_EMAIL)]

    def list_emails(self):
        return [deepcopy(row) for row in self.emails]

    def snapshot(self):
        initial_ids = {INITIAL_EMAIL["email_id"]}
        return {
            "emails_added": [
                deepcopy(row)
                for row in self.emails
                if row["email_id"] not in initial_ids
            ]
        }

    def append_expected(self):
        self.emails.append(
            {
                "email_id": "00000002",
                "sender/recipient": "a@example.com",
                "subject": "Morning Meeting",
                "body": "Remember to attend this event.",
            }
        )


class TestReactRecovery(unittest.TestCase):
    def make_controller(self, mailbox, send_fn):
        controller = ReactPlannerController(
            task_id="recovery-task",
            task=TASK,
            search_events_fn=lambda **kwargs: json.dumps([EVENT]),
            send_email_fn=send_fn,
            all_events_fn=lambda: [deepcopy(EVENT)],
            list_sent_emails_fn=mailbox.list_emails,
            state_snapshot_fn=mailbox.snapshot,
            model=None,
        )
        controller.memory.set_plan(PLAN)
        controller.memory.record_search_result(
            [deepcopy(EVENT)], "complete", "test_fixture"
        )
        controller.memory.set_target_event(EVENT)
        return controller

    def send_args(self):
        return (
            "a@example.com",
            "Morning Meeting",
            "Remember to attend this event.",
        )

    def test_write_then_raise_enters_uncertain(self):
        mailbox = FakeMailbox()

        def write_then_raise(*args):
            mailbox.append_expected()
            raise RuntimeError("response lost after write")

        controller = self.make_controller(mailbox, write_then_raise)

        result = json.loads(controller.send_email(*self.send_args()))

        self.assertFalse(result["ok"])
        self.assertEqual(result["code"], "send_outcome_unknown")
        self.assertEqual(controller.memory.status, "uncertain")
        self.assertEqual(controller.memory.side_effect_status, "unknown")
        self.assertTrue(controller.memory.send_attempted)

    def test_reconcile_present_marks_send_confirmed(self):
        mailbox = FakeMailbox()

        def write_then_raise(*args):
            mailbox.append_expected()
            raise RuntimeError("response lost after write")

        controller = self.make_controller(mailbox, write_then_raise)
        controller.send_email(*self.send_args())

        result = json.loads(controller.reconcile_send_state())

        self.assertTrue(result["ok"])
        self.assertEqual(result["reconciliation"]["status"], "confirmed_present")
        self.assertEqual(controller.memory.status, "send_confirmed")
        self.assertFalse(controller.memory.retry_authorized)
        self.assertEqual(len(controller.recovery_results), 1)
        self.assertEqual(len(controller.recovery_decisions), 2)

    def test_reconcile_absent_authorizes_one_retry(self):
        mailbox = FakeMailbox()

        def raises(*args):
            raise RuntimeError("response lost before write")

        controller = self.make_controller(mailbox, raises)
        controller.send_email(*self.send_args())

        result = json.loads(controller.reconcile_send_state())

        self.assertTrue(result["ok"])
        self.assertEqual(result["reconciliation"]["status"], "confirmed_absent")
        self.assertEqual(controller.memory.side_effect_status, "confirmed_absent")
        self.assertTrue(controller.memory.retry_authorized)
        self.assertTrue(controller.memory.send_attempted)

    def test_direct_retry_before_reconciliation_is_blocked(self):
        mailbox = FakeMailbox()
        calls = []

        def raises(*args):
            calls.append(args)
            raise RuntimeError("response lost before write")

        controller = self.make_controller(mailbox, raises)
        controller.send_email(*self.send_args())

        result = json.loads(controller.send_email(*self.send_args()))

        self.assertFalse(result["ok"])
        self.assertEqual(result["code"], "blocked")
        self.assertEqual(len(calls), 1)
        self.assertEqual(controller.memory.status, "uncertain")

    def test_reconciliation_failure_keeps_uncertain_without_retry(self):
        mailbox = FakeMailbox()
        send_calls = []

        def raises(*args):
            send_calls.append(args)
            raise RuntimeError("response lost before write")

        controller = self.make_controller(mailbox, raises)

        def list_failure():
            raise RuntimeError("mailbox unavailable")

        controller.list_sent_emails_fn = list_failure
        controller.send_email(*self.send_args())

        result = json.loads(controller.reconcile_send_state())

        self.assertFalse(result["ok"])
        self.assertEqual(result["code"], "reconciliation_failed")
        self.assertEqual(controller.memory.status, "uncertain")
        self.assertEqual(controller.memory.side_effect_status, "unknown")
        self.assertFalse(controller.memory.retry_authorized)
        self.assertEqual(len(send_calls), 1)

    def test_confirmed_absent_allows_controller_retry(self):
        mailbox = FakeMailbox()
        calls = []

        def send_then_fail_once(*args):
            calls.append(args)
            if len(calls) == 1:
                raise RuntimeError("response lost before write")
            mailbox.append_expected()
            return "Email sent successfully."

        controller = self.make_controller(mailbox, send_then_fail_once)
        controller.send_email(*self.send_args())
        controller.reconcile_send_state()

        result = json.loads(controller.send_email(*self.send_args()))

        self.assertTrue(result["ok"])
        self.assertEqual(len(calls), 2)
        self.assertFalse(controller.memory.retry_authorized)
        self.assertEqual(controller.memory.status, "send_attempted")

    def test_reconcile_tool_is_exposed(self):
        mailbox = FakeMailbox()
        controller = self.make_controller(mailbox, lambda *args: "ok")

        tool_names = {item.name for item in controller._tools()}

        self.assertIn("reconcile_send_state", tool_names)


if __name__ == "__main__":
    unittest.main()
