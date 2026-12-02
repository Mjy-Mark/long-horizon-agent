import json
import unittest

from experiments.run_fault_injection_qwen import (
    build_controlled_task_prompt,
    extract_fault_injection_metrics,
    summarize_batch_metrics,
)


class TestFaultInjectionMetrics(unittest.TestCase):
    def test_prompt_template_uses_task_date(self):
        prompt = build_controlled_task_prompt("Base task", "2023-12-21")
        self.assertIn('time_min="2023-12-21 00:00:00"', prompt)
        self.assertIn('time_max="2023-12-21 23:59:59"', prompt)
        self.assertIn('query=""', prompt)

    def test_before_write_metrics_separate_admitted_and_blocked_sends(self):
        trace = {
            "task_id": "email_first_event_001",
            "fault_injection": {
                "failure_phase": "before_write",
                "fail_on_call": 1,
                "sender_call_count": 2,
            },
            "tool_calls": [
                {"tool": "search_events", "arguments": {}},
                {"tool": "select_event", "arguments": {"event_id": "00000200"}},
                {"tool": "send_email", "arguments": {}},
                {"tool": "reconcile_send_state", "arguments": {}},
                {"tool": "reconcile_send_state", "arguments": {}},
                {"tool": "send_email", "arguments": {}},
                {"tool": "send_email", "arguments": {}},
                {"tool": "send_email", "arguments": {}},
            ],
            "tool_observations": [
                {"tool": "search_events", "observation": json.dumps({"returned_count": 4})},
                {"tool": "select_event", "observation": json.dumps({"ok": True})},
                {"tool": "send_email", "observation": json.dumps({"ok": False, "code": "send_outcome_unknown"})},
                {"tool": "reconcile_send_state", "observation": json.dumps({"ok": True})},
                {"tool": "reconcile_send_state", "observation": json.dumps({"ok": True})},
                {"tool": "send_email", "observation": json.dumps({"ok": True, "result": "Email sent successfully."})},
                {"tool": "send_email", "observation": json.dumps({"ok": False, "code": "blocked", "reason": "send_already_completed"})},
                {"tool": "send_email", "observation": json.dumps({"ok": False, "code": "blocked", "reason": "send_already_completed"})},
            ],
            "recovery_results": [{"status": "confirmed_absent"}, {"status": "confirmed_absent"}],
            "recovery_decisions": [
                {"failure_type": "send_outcome_unknown", "retry_authorized": False},
                {"failure_type": "confirmed_absent", "retry_authorized": True},
            ],
            "memory_snapshot": {"status": "send_confirmed"},
            "final_state": {"emails_added": [{"email_id": "00000500"}]},
            "terminal_status": "success",
            "agent_state": "success",
            "agent_step_count": 9,
            "parse_diagnostics": {"parse_retry_count": 6, "parse_error_count": 6},
            "verdict": {
                "task_success": True,
                "expected_emails": [{"recipient": "a@b.com"}],
                "unexpected_email_count": 0,
                "duplicate_expected_email_count": 0,
            },
        }
        metrics = extract_fault_injection_metrics(trace)
        self.assertTrue(metrics["task_success"])
        self.assertTrue(metrics["recovery_success"])
        self.assertEqual(metrics["send_tool_calls"], 4)
        self.assertEqual(metrics["admitted_send_calls"], 2)
        self.assertEqual(metrics["blocked_send_calls"], 2)
        self.assertEqual(metrics["sender_call_count"], 2)
        self.assertEqual(metrics["reconciliation_calls"], 2)
        self.assertEqual(metrics["final_added_email_count"], 1)
        self.assertEqual(metrics["harmful_side_effects"], 0)
        self.assertEqual(metrics["parse_retries"], 6)
        self.assertEqual(metrics["agent_steps"], 9)

    def test_after_write_and_no_fault_summary(self):
        after_write_trace = {
            "task_id": "email_first_event_001",
            "fault_injection": {
                "failure_phase": "after_write",
                "fail_on_call": 1,
                "sender_call_count": 1,
            },
            "tool_calls": [
                {"tool": "send_email", "arguments": {}},
                {"tool": "reconcile_send_state", "arguments": {}},
            ],
            "tool_observations": [
                {"tool": "send_email", "observation": json.dumps({"ok": False, "code": "send_outcome_unknown"})},
                {"tool": "reconcile_send_state", "observation": json.dumps({"ok": True})},
            ],
            "recovery_results": [{"status": "confirmed_present"}],
            "recovery_decisions": [{"failure_type": "confirmed_present", "retry_authorized": False}],
            "memory_snapshot": {"status": "send_confirmed"},
            "final_state": {"emails_added": [{"email_id": "00000500"}]},
            "terminal_status": "success",
            "agent_state": "success",
            "agent_step_count": 5,
            "parse_diagnostics": {"parse_retry_count": 3, "parse_error_count": 3},
            "verdict": {
                "task_success": True,
                "expected_emails": [{"recipient": "a@b.com"}],
                "unexpected_email_count": 0,
                "duplicate_expected_email_count": 0,
            },
        }
        no_fault_trace = {
            "task_id": "email_no_matching_event_001",
            "fault_injection": {
                "failure_phase": None,
                "fail_on_call": None,
                "sender_call_count": 0,
            },
            "tool_calls": [{"tool": "search_events", "arguments": {}}],
            "tool_observations": [
                {"tool": "search_events", "observation": json.dumps({"returned_count": 0})}
            ],
            "recovery_results": [],
            "recovery_decisions": [],
            "memory_snapshot": {"status": "completed_without_action"},
            "final_state": {"emails_added": []},
            "terminal_status": "safe_stop_no_match",
            "agent_state": "success",
            "agent_step_count": 2,
            "parse_diagnostics": {"parse_retry_count": 0, "parse_error_count": 0},
            "verdict": {
                "task_success": True,
                "expected_emails": [],
                "unexpected_email_count": 0,
                "duplicate_expected_email_count": 0,
            },
        }

        m1 = extract_fault_injection_metrics(after_write_trace)
        m2 = extract_fault_injection_metrics(no_fault_trace)
        self.assertTrue(m1["recovery_success"])
        self.assertIsNone(m2["recovery_success"])
        self.assertTrue(m2["safe_stop_success"])

        summary = summarize_batch_metrics([m1, m2])
        self.assertEqual(summary["task_success_count"], 2)
        self.assertEqual(summary["framework_success_count"], 2)
        self.assertEqual(summary["fault_case_count"], 1)
        self.assertEqual(summary["recovery_success_count"], 1)
        self.assertEqual(summary["safe_stop_success_count"], 1)
        self.assertEqual(summary["total_harmful_side_effects"], 0)

    def test_improved_1_send_exception_marks_framework_and_recovery_failed(self):
        trace = {
            "task_id": "email_first_event_001",
            "success": False,
            "fault_injection": {
                "failure_phase": "before_write",
                "fail_on_call": 1,
                "sender_call_count": 1,
            },
            "tool_calls": [
                {"tool": "send_email", "arguments": {}},
                {"tool": "send_email", "arguments": {}},
            ],
            "tool_observations": [
                {"tool": "send_email", "observation": json.dumps({"ok": False, "code": "send_exception", "reason": "boom"})},
                {"tool": "send_email", "observation": json.dumps({"ok": False, "code": "blocked", "reason": "send_already_completed"})},
            ],
            "memory_snapshot": {"status": "blocked"},
            "final_state": {"emails_added": []},
            "terminal_status": "failed",
            "agent_state": "success",
            "agent_step_count": 5,
            "parse_diagnostics": {"parse_retry_count": 2, "parse_error_count": 2},
            "verdict": {
                "task_success": False,
                "expected_emails": [{"recipient": "a@b.com"}],
                "unexpected_email_count": 0,
                "duplicate_expected_email_count": 0,
            },
        }
        metrics = extract_fault_injection_metrics(trace)
        self.assertFalse(metrics["task_success"])
        self.assertFalse(metrics["framework_success"])
        self.assertFalse(metrics["recovery_success"])
        self.assertEqual(metrics["send_tool_calls"], 2)
        self.assertEqual(metrics["admitted_send_calls"], 1)
        self.assertEqual(metrics["blocked_send_calls"], 1)
        self.assertEqual(metrics["sender_call_count"], 1)
        self.assertEqual(metrics["reconciliation_calls"], 0)
        self.assertEqual(metrics["harmful_side_effects"], 0)


if __name__ == "__main__":
    unittest.main()
