import unittest

from planning_memory import TaskMemory
from recovery_manager import RecoveryManager


class TestRecoveryManager(unittest.TestCase):
    def setUp(self):
        self.manager = RecoveryManager()

    def _memory_after_send_attempt(self) -> TaskMemory:
        memory = TaskMemory(task_id="recovery-task", target_date="2023-11-30")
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
        memory.mark_uncertain({"code": "send_outcome_unknown"})
        return memory

    def test_unknown_send_requires_reconciliation(self):
        decision = self.manager.classify_send_failure(
            {
                "code": "send_outcome_unknown",
                "message": "response lost after write",
            }
        )

        self.assertTrue(decision.recoverable)
        self.assertEqual(decision.failure_type, "send_outcome_unknown")
        self.assertEqual(decision.allowed_actions, ["reconcile_send_state"])
        self.assertTrue(decision.requires_reconciliation)
        self.assertFalse(decision.retry_authorized)
        self.assertEqual(decision.reason, "发送结果未知，必须先查询环境状态")

    def test_confirmed_present_marks_memory_confirmed(self):
        memory = self._memory_after_send_attempt()

        decision = self.manager.apply_reconciliation(
            memory,
            {"status": "confirmed_present"},
        )

        self.assertEqual(memory.status, "send_confirmed")
        self.assertTrue(memory.send_confirmed)
        self.assertEqual(memory.side_effect_status, "confirmed_present")
        self.assertFalse(memory.retry_authorized)
        self.assertFalse(decision.retry_authorized)

    def test_confirmed_absent_authorizes_retry(self):
        memory = self._memory_after_send_attempt()

        decision = self.manager.apply_reconciliation(
            memory,
            {"status": "confirmed_absent"},
        )

        self.assertTrue(decision.retry_authorized)
        self.assertEqual(decision.allowed_actions, ["retry_send"])
        self.assertEqual(memory.side_effect_status, "confirmed_absent")
        self.assertTrue(memory.retry_authorized)
        self.assertTrue(memory.send_attempted)
        self.assertEqual(memory.status, "uncertain")

    def test_duplicate_present_blocks_recovery(self):
        memory = self._memory_after_send_attempt()

        decision = self.manager.apply_reconciliation(
            memory,
            {"status": "duplicate_present"},
        )

        self.assertFalse(decision.recoverable)
        self.assertEqual(memory.status, "failed")
        self.assertEqual(memory.side_effect_status, "duplicate_present")
        self.assertFalse(memory.retry_authorized)

    def test_unexpected_present_blocks_recovery(self):
        memory = self._memory_after_send_attempt()

        decision = self.manager.apply_reconciliation(
            memory,
            {"status": "unexpected_present"},
        )

        self.assertFalse(decision.recoverable)
        self.assertEqual(memory.status, "failed")
        self.assertEqual(memory.side_effect_status, "unexpected_present")
        self.assertFalse(memory.retry_authorized)

    def test_reconciliation_failure_keeps_state_uncertain(self):
        memory = self._memory_after_send_attempt()

        decision = self.manager.handle_reconciliation_failure(
            memory,
            {"code": "reconciliation_unavailable"},
        )

        self.assertFalse(decision.retry_authorized)
        self.assertEqual(memory.status, "uncertain")
        self.assertEqual(memory.side_effect_status, "unknown")
        self.assertFalse(memory.retry_authorized)
        self.assertEqual(
            memory.last_failure["code"],
            "reconciliation_unavailable",
        )


if __name__ == "__main__":
    unittest.main()
