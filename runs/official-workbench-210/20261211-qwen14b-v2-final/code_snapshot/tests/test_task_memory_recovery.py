import unittest

from planning_memory import TaskMemory, TaskMemoryError


class TestTaskMemoryRecovery(unittest.TestCase):
    def _memory_after_send_attempt(self) -> TaskMemory:
        memory = TaskMemory(task_id="task-recovery", target_date="2023-11-30")
        memory.set_target_event(
            {
                "event_id": "001",
                "event_name": "Morning Meeting",
                "participant_email": "a@example.com",
                "event_start": "2023-11-30 09:30:00",
            }
        )
        memory.prepare_email("a@example.com", "Morning Meeting", "Reminder")
        memory.mark_send_attempted()
        return memory

    def test_mark_uncertain_records_unknown_side_effect(self):
        memory = self._memory_after_send_attempt()

        memory.mark_uncertain({"code": "send_outcome_unknown"})

        self.assertEqual(memory.status, "uncertain")
        self.assertEqual(memory.side_effect_status, "unknown")
        self.assertEqual(memory.last_failure["code"], "send_outcome_unknown")

    def test_mark_uncertain_disables_retry(self):
        memory = self._memory_after_send_attempt()
        memory.retry_authorized = True

        memory.mark_uncertain({"code": "send_outcome_unknown"})

        self.assertFalse(memory.retry_authorized)

    def test_record_recovery_increments_attempts(self):
        memory = self._memory_after_send_attempt()
        memory.mark_uncertain({"code": "send_outcome_unknown"})

        memory.record_recovery(
            "reconcile_send_state",
            {"status": "confirmed_present"},
        )

        self.assertEqual(memory.recovery_attempts, 1)
        self.assertEqual(
            memory.recovery_history[0]["action"],
            "reconcile_send_state",
        )
        self.assertEqual(
            memory.recovery_history[0]["side_effect_status"],
            "unknown",
        )

    def test_snapshot_contains_recovery_fields(self):
        memory = self._memory_after_send_attempt()
        memory.mark_uncertain({"code": "send_outcome_unknown"})
        memory.record_recovery(
            "reconcile_send_state",
            {"status": "confirmed_present"},
        )

        snapshot = memory.snapshot()

        self.assertEqual(snapshot["side_effect_status"], "unknown")
        self.assertEqual(
            snapshot["last_failure"]["code"],
            "send_outcome_unknown",
        )
        self.assertEqual(snapshot["recovery_attempts"], 1)
        self.assertEqual(len(snapshot["recovery_history"]), 1)
        self.assertFalse(snapshot["retry_authorized"])


if __name__ == "__main__":
    unittest.main()
