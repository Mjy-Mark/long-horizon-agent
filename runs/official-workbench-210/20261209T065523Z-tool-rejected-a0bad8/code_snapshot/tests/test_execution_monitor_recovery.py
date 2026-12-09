import unittest

from execution_monitor import ExecutionMonitor, MonitorViolation
from planning_memory import TaskMemory


EVENT = {
    "event_id": "001",
    "event_name": "Morning Meeting",
    "participant_email": "a@example.com",
    "event_start": "2023-11-30T09:30:00",
}

RECIPIENT = "a@example.com"
SUBJECT = "Morning Meeting"
BODY = "Reminder"


def prepared_memory() -> TaskMemory:
    memory = TaskMemory("task-retry", "2023-11-30")
    memory.set_target_event(EVENT)
    memory.prepare_email(RECIPIENT, SUBJECT, BODY)
    return memory


def authorize_retry(memory: TaskMemory) -> None:
    memory.mark_uncertain({"code": "send_outcome_unknown"})
    memory.side_effect_status = "confirmed_absent"
    memory.retry_authorized = True


class TestExecutionMonitorRecovery(unittest.TestCase):
    def test_first_send_is_allowed(self):
        memory = prepared_memory()
        monitor = ExecutionMonitor()
        calls = []

        result = monitor.guarded_send_email(
            memory,
            lambda *args: calls.append(args) or "sent",
            RECIPIENT,
            SUBJECT,
            BODY,
        )

        self.assertEqual(result, "sent")
        self.assertEqual(len(calls), 1)
        self.assertTrue(memory.send_attempted)
        self.assertEqual(monitor.send_count, 1)

    def test_second_send_after_first_attempt_is_blocked(self):
        memory = prepared_memory()
        monitor = ExecutionMonitor()
        monitor.guarded_send_email(memory, lambda *args: "sent", RECIPIENT, SUBJECT, BODY)

        with self.assertRaises(MonitorViolation) as context:
            monitor.guarded_send_email(
                memory, lambda *args: "sent", RECIPIENT, SUBJECT, BODY
            )

        self.assertEqual(context.exception.reason, "send_already_attempted")
        self.assertEqual(monitor.send_count, 1)

    def test_confirmed_absent_allows_one_retry(self):
        memory = prepared_memory()
        monitor = ExecutionMonitor()
        calls = []
        monitor.guarded_send_email(
            memory,
            lambda *args: calls.append(args) or "first",
            RECIPIENT,
            SUBJECT,
            BODY,
        )
        authorize_retry(memory)

        result = monitor.guarded_send_email(
            memory,
            lambda *args: calls.append(args) or "retry",
            RECIPIENT,
            SUBJECT,
            BODY,
        )

        self.assertEqual(result, "retry")
        self.assertEqual(len(calls), 2)
        self.assertFalse(memory.retry_authorized)
        self.assertEqual(monitor.send_count, 2)

    def test_second_retry_is_blocked(self):
        memory = prepared_memory()
        monitor = ExecutionMonitor()
        monitor.guarded_send_email(memory, lambda *args: "first", RECIPIENT, SUBJECT, BODY)
        authorize_retry(memory)
        monitor.guarded_send_email(memory, lambda *args: "retry", RECIPIENT, SUBJECT, BODY)

        with self.assertRaises(MonitorViolation) as context:
            monitor.guarded_send_email(
                memory, lambda *args: "retry-again", RECIPIENT, SUBJECT, BODY
            )

        self.assertEqual(context.exception.reason, "retry_already_used")
        self.assertEqual(monitor.send_count, 2)

    def test_unknown_state_blocks_retry(self):
        memory = prepared_memory()
        monitor = ExecutionMonitor()
        monitor.guarded_send_email(memory, lambda *args: "first", RECIPIENT, SUBJECT, BODY)
        memory.mark_uncertain({"code": "send_outcome_unknown"})
        memory.retry_authorized = True

        with self.assertRaises(MonitorViolation) as context:
            monitor.guarded_send_email(
                memory, lambda *args: "retry", RECIPIENT, SUBJECT, BODY
            )

        self.assertEqual(context.exception.reason, "retry_side_effect_not_absent")

    def test_confirmed_present_state_blocks_retry(self):
        memory = prepared_memory()
        monitor = ExecutionMonitor()
        monitor.guarded_send_email(memory, lambda *args: "first", RECIPIENT, SUBJECT, BODY)
        memory.side_effect_status = "confirmed_present"
        memory.retry_authorized = True

        with self.assertRaises(MonitorViolation) as context:
            monitor.guarded_send_email(
                memory, lambda *args: "retry", RECIPIENT, SUBJECT, BODY
            )

        self.assertEqual(context.exception.reason, "retry_side_effect_not_absent")

    def test_duplicate_state_blocks_retry(self):
        memory = prepared_memory()
        monitor = ExecutionMonitor()
        monitor.guarded_send_email(memory, lambda *args: "first", RECIPIENT, SUBJECT, BODY)
        memory.side_effect_status = "duplicate_present"
        memory.retry_authorized = True

        with self.assertRaises(MonitorViolation) as context:
            monitor.guarded_send_email(
                memory, lambda *args: "retry", RECIPIENT, SUBJECT, BODY
            )

        self.assertEqual(context.exception.reason, "retry_side_effect_not_absent")

    def test_retry_parameters_must_match_prepared_email(self):
        cases = (
            ("wrong@example.com", SUBJECT, BODY, "recipient_mismatch"),
            (RECIPIENT, "Wrong subject", BODY, "subject_mismatch"),
            (RECIPIENT, SUBJECT, "Wrong body", "body_mismatch"),
        )

        for recipient, subject, body, expected_reason in cases:
            with self.subTest(expected_reason=expected_reason):
                memory = prepared_memory()
                monitor = ExecutionMonitor()
                monitor.guarded_send_email(
                    memory, lambda *args: "first", RECIPIENT, SUBJECT, BODY
                )
                authorize_retry(memory)

                with self.assertRaises(MonitorViolation) as context:
                    monitor.guarded_send_email(
                        memory, lambda *args: "retry", recipient, subject, body
                    )

                self.assertEqual(context.exception.reason, expected_reason)
                self.assertTrue(memory.retry_authorized)
                self.assertEqual(monitor.send_count, 1)

    def test_retry_exception_does_not_allow_another_retry(self):
        memory = prepared_memory()
        monitor = ExecutionMonitor()
        monitor.guarded_send_email(memory, lambda *args: "first", RECIPIENT, SUBJECT, BODY)
        authorize_retry(memory)

        def raises(*args):
            raise RuntimeError("retry transport error")

        with self.assertRaises(RuntimeError):
            monitor.guarded_send_email(memory, raises, RECIPIENT, SUBJECT, BODY)

        self.assertFalse(memory.retry_authorized)
        with self.assertRaises(MonitorViolation) as context:
            monitor.guarded_send_email(
                memory, lambda *args: "retry-again", RECIPIENT, SUBJECT, BODY
            )

        self.assertEqual(context.exception.reason, "retry_already_used")
        self.assertEqual(monitor.send_count, 2)


if __name__ == "__main__":
    unittest.main()
