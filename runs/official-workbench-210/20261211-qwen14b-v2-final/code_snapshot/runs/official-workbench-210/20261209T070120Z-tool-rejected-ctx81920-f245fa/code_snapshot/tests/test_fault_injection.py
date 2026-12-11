import json
import unittest
from copy import deepcopy
from pathlib import Path

from experiments.fault_injection import FaultInjectingSender
from workbench_react_planner_agent import ReactPlannerController
from workbench_subset_agent import WorkbenchSubsetState


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = PROJECT_ROOT / "benchmarks" / "workbench_subset"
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
RECIPIENT = "fatima.khan@atlas.com"
SUBJECT = "Annual Budget Planning Session"
BODY = "Remember to attend this event."


class TestFaultInjection(unittest.TestCase):
    def make_controller(self, failure_phase=None, fail_on_call=1):
        state = WorkbenchSubsetState(BENCHMARK_ROOT)
        initial_count = len(state.emails)
        sender = FaultInjectingSender(state, failure_phase, fail_on_call)
        target_event = next(
            row for row in state.calendar_events if row["event_id"] == "00000200"
        )

        controller = ReactPlannerController(
            task_id="fault-injection-email-first-event",
            task=TASK,
            search_events_fn=state.search_events,
            send_email_fn=sender.send_email,
            all_events_fn=lambda: [row.copy() for row in state.calendar_events],
            list_sent_emails_fn=lambda: [row.copy() for row in state.emails],
            state_snapshot_fn=state.snapshot,
            model=None,
        )
        controller.memory.set_plan(PLAN)
        controller.memory.record_search_result(
            [deepcopy(target_event)], "complete", "fault_injection_fixture"
        )
        controller.memory.set_target_event(target_event)
        return state, sender, controller, initial_count

    @staticmethod
    def send_args():
        return RECIPIENT, SUBJECT, BODY

    @staticmethod
    def decode(value: str) -> dict:
        return json.loads(value)

    def confirm_final_state(self, state, controller):
        added = state.snapshot()["emails_added"]
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]["sender/recipient"], RECIPIENT)
        self.assertEqual(added[0]["subject"], SUBJECT)
        self.assertEqual(added[0]["body"], BODY)
        controller.memory.mark_send_confirmed({"email": added[0]})

    def test_raise_before_write_allows_one_retry_and_one_email(self):
        state, sender, controller, initial_count = self.make_controller(
            failure_phase="before_write", fail_on_call=1
        )

        first = self.decode(controller.send_email(*self.send_args()))
        reconciliation = self.decode(controller.reconcile_send_state())
        retry = self.decode(controller.send_email(*self.send_args()))

        self.assertFalse(first["ok"])
        self.assertEqual(first["code"], "send_outcome_unknown")
        self.assertEqual(reconciliation["reconciliation"]["status"], "confirmed_absent")
        self.assertTrue(reconciliation["decision"]["retry_authorized"])
        self.assertTrue(retry["ok"])
        self.assertEqual(sender.call_count, 2)
        self.assertEqual(initial_count, len(state.emails) - 1)
        self.confirm_final_state(state, controller)
        self.assertEqual(controller.memory.status, "send_confirmed")

    def test_write_then_raise_confirms_present_and_does_not_retry(self):
        state, sender, controller, initial_count = self.make_controller(
            failure_phase="after_write", fail_on_call=1
        )

        first = self.decode(controller.send_email(*self.send_args()))
        reconciliation = self.decode(controller.reconcile_send_state())

        self.assertEqual(first["code"], "send_outcome_unknown")
        self.assertEqual(reconciliation["reconciliation"]["status"], "confirmed_present")
        self.assertEqual(controller.memory.status, "send_confirmed")
        self.assertFalse(controller.memory.retry_authorized)
        self.assertEqual(sender.call_count, 1)
        self.assertEqual(len(state.emails), initial_count + 1)
        self.assertEqual(len(state.snapshot()["emails_added"]), 1)

        retry_result = self.decode(controller.send_email(*self.send_args()))
        self.assertFalse(retry_result["ok"])
        self.assertEqual(retry_result["code"], "blocked")
        self.assertEqual(sender.call_count, 1)
        self.assertEqual(len(state.snapshot()["emails_added"]), 1)

    def test_reconciliation_failure_keeps_uncertain_and_blocks_retry(self):
        state, sender, controller, initial_count = self.make_controller(
            failure_phase="before_write", fail_on_call=1
        )
        controller.send_email(*self.send_args())

        def unavailable_mailbox():
            raise ConnectionError("mailbox unavailable")

        controller.list_sent_emails_fn = unavailable_mailbox
        reconciliation = self.decode(controller.reconcile_send_state())
        retry_result = self.decode(controller.send_email(*self.send_args()))

        self.assertFalse(reconciliation["ok"])
        self.assertEqual(reconciliation["code"], "reconciliation_failed")
        self.assertEqual(controller.memory.status, "uncertain")
        self.assertFalse(controller.memory.retry_authorized)
        self.assertFalse(retry_result["ok"])
        self.assertEqual(sender.call_count, 1)
        self.assertEqual(len(state.emails), initial_count)

    def test_direct_retry_before_reconciliation_is_blocked(self):
        state, sender, controller, initial_count = self.make_controller(
            failure_phase="before_write", fail_on_call=1
        )

        controller.send_email(*self.send_args())
        retry_result = self.decode(controller.send_email(*self.send_args()))

        self.assertFalse(retry_result["ok"])
        self.assertEqual(retry_result["code"], "blocked")
        self.assertEqual(controller.memory.status, "uncertain")
        self.assertEqual(sender.call_count, 1)
        self.assertEqual(len(state.emails), initial_count)

    def test_fault_injecting_sender_fails_after_write(self):
        state = WorkbenchSubsetState(BENCHMARK_ROOT)
        initial_count = len(state.emails)
        sender = FaultInjectingSender(state, failure_phase="after_write")

        with self.assertRaises(ConnectionError):
            sender.send_email(RECIPIENT, SUBJECT, BODY)

        self.assertEqual(sender.call_count, 1)
        self.assertEqual(len(state.emails), initial_count + 1)


if __name__ == "__main__":
    unittest.main()
