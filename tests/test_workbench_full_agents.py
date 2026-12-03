import os
import unittest
from pathlib import Path

from workbench_full_agents import (
    GenericSideEffectMonitor,
    GenericStateReconciler,
    MultiToolFaultInjector,
    ensure_workbench_on_path,
    snapshot_tool_state,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKBENCH_REPO = PROJECT_ROOT / "third_party" / "WorkBench-local-qwen"


class TestWorkbenchFullAgents(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_cwd = os.getcwd()
        ensure_workbench_on_path()
        os.chdir(WORKBENCH_REPO)
        from src.tools.state import reset_state

        reset_state()

    def tearDown(self) -> None:
        from src.tools.state import reset_state

        reset_state()
        os.chdir(self._orig_cwd)

    def test_reconciler_detects_calendar_and_crm_and_task_mutations(self):
        from src.tools import calendar, customer_relationship_manager, email, project_management
        from src.tools.state import get_state

        reconciler = GenericStateReconciler()

        # 1. Calendar create_event -> confirmed_present
        before = snapshot_tool_state(get_state())
        args = {
            "event_name": "Sync",
            "participant_email": "sam@atlas.com",
            "event_start": "2023-12-01 10:00:00",
            "duration": "30",
        }
        calendar.create_event(**args)
        after = snapshot_tool_state(get_state())
        res = reconciler.reconcile_action_state(before, after, "calendar.create_event", args)
        self.assertEqual(res["status"], "confirmed_present")

        # 2. Email send_email absent -> confirmed_absent
        before_email = snapshot_tool_state(get_state())
        email_args = {"recipient": "a@b.com", "subject": "Hi", "body": "Hello"}
        res_abs = reconciler.reconcile_action_state(
            before_email, before_email, "email.send_email", email_args
        )
        self.assertEqual(res_abs["status"], "confirmed_absent")

        # 3. Duplicate email -> duplicate_present
        email.send_email(**email_args)
        email.send_email(**email_args)
        after_dup = snapshot_tool_state(get_state())
        res_dup = reconciler.reconcile_action_state(
            before_email, after_dup, "email.send_email", email_args
        )
        self.assertEqual(res_dup["status"], "duplicate_present")

        # 4. Project management create_task -> confirmed_present
        before_pm = snapshot_tool_state(get_state())
        pm_args = {
            "task_name": "Improve latency",
            "assigned_to_email": "leila.azizi@atlas.com",
            "list_name": "Backlog",
            "due_date": "2023-12-08",
            "board": "Front end",
        }
        project_management.create_task(**pm_args)
        after_pm = snapshot_tool_state(get_state())
        res_pm = reconciler.reconcile_action_state(
            before_pm, after_pm, "project_management.create_task", pm_args
        )
        self.assertEqual(res_pm["status"], "confirmed_present")

        # 5. CRM delete_customer -> confirmed_present
        before_crm = snapshot_tool_state(get_state())
        first_cid = str(get_state().crm_data.iloc[0]["customer_id"])
        customer_relationship_manager.delete_customer(customer_id=first_cid)
        after_crm = snapshot_tool_state(get_state())
        res_crm = reconciler.reconcile_action_state(
            before_crm,
            after_crm,
            "customer_relationship_manager.delete_customer",
            {"customer_id": first_cid},
        )
        self.assertEqual(res_crm["status"], "confirmed_present")

    def test_monitor_blocks_read_before_write_and_duplicates(self):
        from src.tools import email
        from src.tools.state import get_state

        monitor = GenericSideEffectMonitor(enable_recovery=False, require_read_before_write=True)
        args = {"recipient": "a@b.com", "subject": "Hi", "body": "Body"}

        obs, admitted = monitor.execute_side_effect(
            tool_name="email.send_email",
            arguments=args,
            tool_fn=lambda: email.send_email(**args),
            state_provider=get_state,
            has_read_tools=True,
        )
        self.assertFalse(admitted)
        self.assertEqual(obs["reason"], "must_read_facts_before_side_effect")

        monitor.record_read()
        obs1, admitted1 = monitor.execute_side_effect(
            tool_name="email.send_email",
            arguments=args,
            tool_fn=lambda: email.send_email(**args),
            state_provider=get_state,
            has_read_tools=True,
        )
        self.assertTrue(admitted1)
        self.assertTrue(obs1["ok"])

        obs2, admitted2 = monitor.execute_side_effect(
            tool_name="email.send_email",
            arguments=args,
            tool_fn=lambda: email.send_email(**args),
            state_provider=get_state,
            has_read_tools=True,
        )
        self.assertFalse(admitted2)
        self.assertEqual(obs2["reason"], "action_already_completed")

    def test_recovery_before_write_after_write_and_reconciliation_failure(self):
        from src.tools import calendar, project_management
        from src.tools.state import get_state, reset_state

        # Case A: before_write on calendar.create_event -> reconcile absent -> retry succeeds once
        monitor = GenericSideEffectMonitor(enable_recovery=True, require_read_before_write=False)
        injector = MultiToolFaultInjector(failure_phase="before_write", fail_on_call=1)
        args = {
            "event_name": "Design Review",
            "participant_email": "sam@atlas.com",
            "event_start": "2023-12-01 13:00:00",
            "duration": "30",
        }
        before_count = len(get_state().calendar_events)
        obs1, adm1 = monitor.execute_side_effect(
            tool_name="calendar.create_event",
            arguments=args,
            tool_fn=lambda: injector.invoke("calendar.create_event", lambda: calendar.create_event(**args)),
            state_provider=get_state,
            has_read_tools=False,
        )
        self.assertTrue(adm1)
        self.assertEqual(obs1["code"], "action_outcome_unknown")
        self.assertEqual(len(get_state().calendar_events), before_count)

        # Direct retry before reconciliation must be blocked
        blk, adm_blk = monitor.execute_side_effect(
            tool_name="calendar.create_event",
            arguments=args,
            tool_fn=lambda: injector.invoke("calendar.create_event", lambda: calendar.create_event(**args)),
            state_provider=get_state,
            has_read_tools=False,
        )
        self.assertFalse(adm_blk)
        self.assertEqual(blk["code"], "blocked")

        # Reconcile -> confirmed_absent -> retry succeeds
        rec = monitor.reconcile_action_state(obs1["action_id"], get_state)
        self.assertEqual(rec["reconciliation"]["status"], "confirmed_absent")
        self.assertTrue(rec["decision"]["retry_authorized"])

        obs2, adm2 = monitor.execute_side_effect(
            tool_name="calendar.create_event",
            arguments=args,
            tool_fn=lambda: injector.invoke("calendar.create_event", lambda: calendar.create_event(**args)),
            state_provider=get_state,
            has_read_tools=False,
        )
        self.assertTrue(adm2)
        self.assertTrue(obs2["ok"])
        self.assertEqual(len(get_state().calendar_events), before_count + 1)

        # Case B: after_write on project_management.create_task -> confirmed_present -> no retry
        reset_state()
        monitor_b = GenericSideEffectMonitor(enable_recovery=True, require_read_before_write=False)
        injector_b = MultiToolFaultInjector(failure_phase="after_write", fail_on_call=1)
        pm_args = {
            "task_name": "Fix bug",
            "assigned_to_email": "leila.azizi@atlas.com",
            "list_name": "Backlog",
            "due_date": "2023-12-08",
            "board": "Front end",
        }
        pm_before = len(get_state().project_tasks)
        obs_b1, _ = monitor_b.execute_side_effect(
            tool_name="project_management.create_task",
            arguments=pm_args,
            tool_fn=lambda: injector_b.invoke(
                "project_management.create_task",
                lambda: project_management.create_task(**pm_args),
            ),
            state_provider=get_state,
            has_read_tools=False,
        )
        self.assertEqual(obs_b1["code"], "action_outcome_unknown")
        self.assertEqual(len(get_state().project_tasks), pm_before + 1)
        rec_b = monitor_b.reconcile_action_state(obs_b1["action_id"], get_state)
        self.assertEqual(rec_b["reconciliation"]["status"], "confirmed_present")
        self.assertFalse(rec_b["decision"]["retry_authorized"])
        blk_b, adm_blk_b = monitor_b.execute_side_effect(
            tool_name="project_management.create_task",
            arguments=pm_args,
            tool_fn=lambda: injector_b.invoke(
                "project_management.create_task",
                lambda: project_management.create_task(**pm_args),
            ),
            state_provider=get_state,
            has_read_tools=False,
        )
        self.assertFalse(adm_blk_b)
        self.assertEqual(len(get_state().project_tasks), pm_before + 1)

        # Case C: reconciliation_failed -> stays uncertain & blocks retry
        reset_state()
        monitor_c = GenericSideEffectMonitor(enable_recovery=True, require_read_before_write=False)
        injector_c = MultiToolFaultInjector(failure_phase="reconciliation_failed", fail_on_call=1)
        obs_c1, _ = monitor_c.execute_side_effect(
            tool_name="project_management.create_task",
            arguments=pm_args,
            tool_fn=lambda: injector_c.invoke(
                "project_management.create_task",
                lambda: project_management.create_task(**pm_args),
            ),
            state_provider=get_state,
            has_read_tools=False,
        )
        rec_c = monitor_c.reconcile_action_state(
            obs_c1["action_id"],
            lambda: injector_c.read_state_for_reconciliation(get_state),
        )
        self.assertFalse(rec_c["ok"])
        self.assertEqual(rec_c["code"], "reconciliation_failed")
        self.assertTrue(monitor_c.has_uncertain_actions())
        blk_c, adm_blk_c = monitor_c.execute_side_effect(
            tool_name="project_management.create_task",
            arguments=pm_args,
            tool_fn=lambda: project_management.create_task(**pm_args),
            state_provider=get_state,
            has_read_tools=False,
        )
        self.assertFalse(adm_blk_c)
        self.assertEqual(blk_c["code"], "blocked")


if __name__ == "__main__":
    unittest.main()
