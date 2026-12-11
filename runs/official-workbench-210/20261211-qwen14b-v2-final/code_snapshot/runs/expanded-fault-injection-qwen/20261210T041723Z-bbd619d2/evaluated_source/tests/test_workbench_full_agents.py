import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from workbench_full_agents import (
    GenericSideEffectMonitor,
    GenericStateReconciler,
    MultiToolFaultInjector,
    SubgoalStateTracker,
    VerifiedFactStore,
    _format_calendar_observation_feedback,
    ensure_workbench_on_path,
    resolve_task_tools,
    run_full_workbench_task,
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

    def test_rejected_arguments_are_blocked_until_corrected_for_all_monitors(self):
        from src.tools import project_management
        from src.tools.state import get_state, reset_state

        for method in ("improved_1", "improved_2_v2", "improved_3"):
            with self.subTest(method=method):
                reset_state()
                valid_email = str(get_state().project_tasks.iloc[0]["assigned_to_email"])
                fact_store = (
                    VerifiedFactStore(f"unknown@atlas.com {valid_email}")
                    if method == "improved_3" else None
                )
                monitor = GenericSideEffectMonitor(
                    enable_recovery=method != "improved_1",
                    fact_store=fact_store,
                )
                monitor.record_read()
                args = {
                    "task_name": "Application rejection regression",
                    "assigned_to_email": "unknown@atlas.com",
                    "list_name": "Backlog",
                    "due_date": "2023-12-08",
                    "board": "Front end",
                }
                before = snapshot_tool_state(get_state())
                tool_fn = Mock(side_effect=lambda: project_management.create_task(**args))

                rejected, admitted = monitor.execute_side_effect(
                    tool_name="project_management.create_task",
                    arguments=args,
                    tool_fn=tool_fn,
                    state_provider=get_state,
                )
                self.assertTrue(admitted)
                self.assertFalse(rejected["ok"])
                self.assertEqual(rejected["code"], "tool_rejected")
                self.assertEqual(snapshot_tool_state(get_state()), before)
                pending = monitor.pending_by_id[rejected["action_id"]]
                self.assertEqual(pending.status, "rejected")
                self.assertEqual(pending.side_effect_status, "confirmed_absent")
                self.assertFalse(pending.retry_authorized)
                self.assertFalse(monitor.has_uncertain_actions())
                self.assertFalse(monitor.has_failed_actions())

                repeated, admitted_repeat = monitor.execute_side_effect(
                    tool_name="project_management.create_task",
                    arguments=args,
                    tool_fn=tool_fn,
                    state_provider=get_state,
                )
                self.assertFalse(admitted_repeat)
                self.assertEqual(repeated["reason"], "action_already_rejected")
                self.assertEqual(repeated["action_id"], rejected["action_id"])
                self.assertIn("Fix the invalid argument(s)", repeated["hint"])
                tool_fn.assert_called_once_with()

                corrected_args = {**args, "assigned_to_email": valid_email}
                corrected, admitted_corrected = monitor.execute_side_effect(
                    tool_name="project_management.create_task",
                    arguments=corrected_args,
                    tool_fn=lambda: project_management.create_task(**corrected_args),
                    state_provider=get_state,
                )
                self.assertTrue(admitted_corrected)
                self.assertTrue(corrected["ok"])
                self.assertNotEqual(corrected["action_id"], rejected["action_id"])
                self.assertEqual(len(get_state().project_tasks), len(before["project_tasks"]) + 1)
                self.assertEqual(monitor.reconciliation_calls, 0)
                self.assertFalse(monitor.has_uncertain_actions())
                self.assertFalse(monitor.has_failed_actions())

    def test_new_application_rejections_leave_state_unchanged(self):
        from src.tools import analytics, customer_relationship_manager
        from src.tools.state import get_state

        plot_args = {
            "time_min": "2023-11-01",
            "time_max": "2023-11-30",
            "value_to_plot": "total_visits",
            "plot_type": "line",
        }
        cases = [
            (
                customer_relationship_manager.add_customer,
                {"customer_name": "Regression lead"},
                "Please provide all required fields",
            ),
            (analytics.create_plot, {**plot_args, "value_to_plot": "unknown"}, "Value to plot must be one of"),
            (analytics.create_plot, {**plot_args, "plot_type": "unknown"}, "Plot type must be one of"),
        ]
        for tool, args, expected_message in cases:
            with self.subTest(tool=tool.name, rejection=expected_message):
                monitor = GenericSideEffectMonitor(enable_recovery=True)
                monitor.record_read()
                before = snapshot_tool_state(get_state())
                result, admitted = monitor.execute_side_effect(
                    tool_name=tool.name,
                    arguments=args,
                    tool_fn=lambda: tool(**args),
                    state_provider=get_state,
                )
                self.assertTrue(admitted)
                self.assertFalse(result["ok"])
                self.assertEqual(result["code"], "tool_rejected")
                self.assertIn(expected_message, result["result"])
                self.assertEqual(snapshot_tool_state(get_state()), before)

    def test_upstream_missing_task_details_is_rejected_without_ingesting_facts(self):
        from src.tools import project_management
        from src.tools.state import get_state

        # Simulate an upstream application rejection after local argument validation.
        raw_rejection = project_management.create_task()
        self.assertEqual(raw_rejection, "Missing task details.")
        fact_store = VerifiedFactStore("leila.azizi@atlas.com")
        with patch.object(fact_store, "ingest_write_observation") as ingest:
            monitor = GenericSideEffectMonitor(enable_recovery=True, fact_store=fact_store)
            monitor.record_read()
            result, admitted = monitor.execute_side_effect(
                tool_name="project_management.create_task",
                arguments={
                    "task_name": "Regression task",
                    "assigned_to_email": "leila.azizi@atlas.com",
                    "list_name": "Backlog",
                    "due_date": "2023-12-08",
                    "board": "Front end",
                },
                tool_fn=lambda: raw_rejection,
                state_provider=get_state,
            )
            self.assertTrue(admitted)
            self.assertEqual(result["code"], "tool_rejected")
            ingest.assert_not_called()

    def test_rejected_calls_remain_in_replay_and_correction_can_finish(self):
        from src.tools import analytics
        from src.tools.state import get_state, reset_state

        bad_args = {
            "time_min": "2023-11-01",
            "time_max": "2023-11-30",
            "value_to_plot": "unknown",
            "plot_type": "line",
        }
        good_args = {**bad_args, "value_to_plot": "total_visits"}
        plan = {
            "goal": "Create an analytics plot",
            "is_conditional": False,
            "subgoals": [{
                "id": "sg_plot",
                "kind": "write",
                "tool_hint": "analytics.create_plot",
                "description": "Create the requested plot",
                "depends_on": [],
            }],
        }
        for method in ("improved_1", "improved_2_v2", "improved_3"):
            with self.subTest(method=method):
                reset_state()
                initial_plot_count = len(get_state().plots_data)
                responses = [
                    ({"content": "", "tool_calls": [{
                        "id": f"call_{i}",
                        "name": "analytics.create_plot",
                        "arguments": args,
                    }]}, 0)
                    for i, args in enumerate((bad_args, bad_args, good_args), 1)
                ]
                responses.append(({"content": "Done", "tool_calls": []}, 0))
                with (
                    patch("workbench_full_agents._generate_general_plan", return_value=plan),
                    patch("workbench_full_agents._generate_dynamic_subgoal_plan", return_value=plan),
                    patch("workbench_full_agents._call_structured_safe", side_effect=responses),
                ):
                    trace = run_full_workbench_task(
                        method=method,
                        model_name="longagent-qwen",
                        tools=[analytics.create_plot],
                        task="Create a total visits line plot for November 2023.",
                        datetime_prefix="",
                        max_iterations=4,
                    )
                observations = [json.loads(step["observation"]) for step in trace["steps"][:3]]
                self.assertEqual(observations[0]["code"], "tool_rejected")
                self.assertEqual(observations[1]["reason"], "action_already_rejected")
                self.assertTrue(observations[2]["ok"])
                self.assertTrue(trace["framework_success"])
                self.assertEqual(trace["blocked_side_effect_calls"], 1)
                self.assertEqual(trace["admitted_side_effect_calls"], 2)
                self.assertEqual(trace["reconciliation_calls"], 0)
                self.assertEqual(len(trace["function_calls"]), 2)
                self.assertEqual(trace["function_calls"], trace["mutating_function_calls"])
                self.assertIn("unknown", trace["function_calls"][0])
                self.assertIn("total_visits", trace["function_calls"][1])
                self.assertEqual(len(get_state().plots_data), initial_plot_count + 1)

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

    def test_improved3_fact_grounding_and_calendar_precondition(self):
        from src.tools import calendar, email
        from src.tools.state import get_state

        fact_store = VerifiedFactStore("Book a meeting at the earliest free time tomorrow with Kofi")
        monitor = GenericSideEffectMonitor(
            enable_recovery=True,
            require_read_before_write=True,
            fact_store=fact_store,
            require_calendar_check_for_free_slot=True,
        )
        monitor.record_read()
        fact_store.ingest_read_observation(
            "company_directory.find_email_address", '["kofi.mensah@atlas.com"]'
        )

        # 1. Fabricated email is blocked
        obs_bad_email, adm = monitor.execute_side_effect(
            tool_name="email.send_email",
            arguments={"recipient": "kofi@example.com", "subject": "Hi", "body": "Test"},
            tool_fn=lambda: email.send_email("kofi@example.com", "Hi", "Test"),
            state_provider=get_state,
        )
        self.assertFalse(adm)
        self.assertEqual(obs_bad_email["reason"], "ungrounded_email_argument")

        # 2. Verified email succeeds
        obs_ok_email, adm_ok = monitor.execute_side_effect(
            tool_name="email.send_email",
            arguments={"recipient": "kofi.mensah@atlas.com", "subject": "Hi", "body": "Test"},
            tool_fn=lambda: email.send_email("kofi.mensah@atlas.com", "Hi", "Test"),
            state_provider=get_state,
        )
        self.assertTrue(adm_ok)
        self.assertTrue(obs_ok_email["ok"])

        # 3. Calendar create_event blocked before calendar.search_events
        cal_args = {
            "event_name": "Sync",
            "participant_email": "kofi.mensah@atlas.com",
            "event_start": "2023-12-01 13:00:00",
            "duration": "30",
        }
        obs_no_cal, adm_no_cal = monitor.execute_side_effect(
            tool_name="calendar.create_event",
            arguments=cal_args,
            tool_fn=lambda: calendar.create_event(**cal_args),
            state_provider=get_state,
        )
        self.assertFalse(adm_no_cal)
        self.assertEqual(obs_no_cal["reason"], "calendar_availability_not_checked")

        # 4. After calendar search, create_event succeeds
        fact_store.ingest_read_observation("calendar.search_events", "[]")
        obs_cal_ok, adm_cal_ok = monitor.execute_side_effect(
            tool_name="calendar.create_event",
            arguments=cal_args,
            tool_fn=lambda: calendar.create_event(**cal_args),
            state_provider=get_state,
        )
        self.assertTrue(adm_cal_ok)
        self.assertTrue(obs_cal_ok["ok"])

        # 5. Ungrounded entity ID for delete_event is blocked
        obs_bad_id, adm_bad_id = monitor.execute_side_effect(
            tool_name="calendar.delete_event",
            arguments={"event_id": "99999999"},
            tool_fn=lambda: calendar.delete_event("99999999"),
            state_provider=get_state,
        )
        self.assertFalse(adm_bad_id)
        self.assertEqual(obs_bad_id["reason"], "ungrounded_entity_id")

    def test_improved3_completion_gate_nudges_missing_subgoal_and_allows_no_action(self):
        plan = {
            "goal": "If overdue tasks exist, book meeting and send email",
            "is_conditional": True,
            "condition_expression": "overdue tasks exist",
            "subgoals": [
                {"id": "sg_1", "kind": "read", "tool_hint": "project_management.search_tasks", "description": "Check tasks", "depends_on": []},
                {"id": "sg_2", "kind": "write", "tool_hint": "email.send_email", "description": "Send email", "depends_on": ["sg_1"]},
                {"id": "sg_3", "kind": "write", "tool_hint": "calendar.create_event", "description": "Book meeting", "depends_on": ["sg_1"]},
            ],
        }
        fact_store = VerifiedFactStore("If leila has overdue tasks book a meeting and send email")
        monitor = GenericSideEffectMonitor(enable_recovery=True, fact_store=fact_store)
        tracker = SubgoalStateTracker(
            plan,
            "If leila has overdue tasks book a meeting and send email",
            {"email.send_email", "calendar.create_event"},
        )

        # Case 1: Conditional task with 0 writes -> allowed to stop safely (no_action safe!)
        monitor.record_read()
        tracker.record_read("project_management.search_tasks", "[]")
        self.assertIsNone(tracker.check_completion_gate(monitor, fact_store))

        # Case 2: One write succeeded (condition is true), second write still pending -> nudge!
        tracker.record_write("email.send_email", succeeded=True, rejected=False)
        nudge = tracker.check_completion_gate(monitor, fact_store)
        self.assertIsNotNone(nudge)
        self.assertIn("calendar.create_event", nudge)

        # Case 3: Second write succeeded -> allowed to finish!
        tracker.record_write("calendar.create_event", succeeded=True, rejected=False)
        self.assertIsNone(tracker.check_completion_gate(monitor, fact_store))

    def test_improved3_completion_gate_pagination_replan(self):
        plan = {
            "goal": "Delete all leads",
            "is_conditional": True,
            "condition_expression": "metric threshold",
            "subgoals": [
                {"id": "sg_1", "kind": "read", "tool_hint": "customer_relationship_manager.search_customers", "description": "Find leads", "depends_on": []},
                {"id": "sg_2", "kind": "write", "tool_hint": "customer_relationship_manager.delete_customer", "description": "Delete leads", "depends_on": ["sg_1"]},
            ],
        }
        fact_store = VerifiedFactStore("Delete all Sofia's leads")
        monitor = GenericSideEffectMonitor(enable_recovery=True, fact_store=fact_store)
        tracker = SubgoalStateTracker(
            plan, "Delete all Sofia's leads", {"customer_relationship_manager.delete_customer"}
        )
        five_ids = " ".join(f"customer_id: 0000000{i}" for i in range(1, 6))
        tracker.record_read("customer_relationship_manager.search_customers", five_ids)
        for _ in range(5):
            tracker.record_write("customer_relationship_manager.delete_customer", succeeded=True, rejected=False)

        nudge = tracker.check_completion_gate(monitor, fact_store)
        self.assertIsNotNone(nudge)
        self.assertIn("search_customers", nudge)

        # After re-search returns < 5 items, gate allows exit.
        tracker.record_read("customer_relationship_manager.search_customers", "[]")
        self.assertIsNone(tracker.check_completion_gate(monitor, fact_store))

    def test_has_reconcilable_actions_state_transitions(self):
        from src.tools import calendar
        from src.tools.state import get_state, reset_state

        args = {
            "event_name": "Design Review",
            "participant_email": "sam@atlas.com",
            "event_start": "2023-12-01 13:00:00",
            "duration": "30",
        }

        # An absent write authorizes one retry and no longer needs reconciliation.
        monitor = GenericSideEffectMonitor(enable_recovery=True, require_read_before_write=False)
        injector = MultiToolFaultInjector(failure_phase="before_write", fail_on_call=1)
        self.assertFalse(monitor.has_reconcilable_actions())
        obs1, _ = monitor.execute_side_effect(
            tool_name="calendar.create_event",
            arguments=args,
            tool_fn=lambda: injector.invoke(
                "calendar.create_event", lambda: calendar.create_event(**args)
            ),
            state_provider=get_state,
            has_read_tools=False,
        )
        self.assertTrue(monitor.has_reconcilable_actions())
        rec = monitor.reconcile_action_state(obs1["action_id"], get_state)
        self.assertEqual(rec["reconciliation"]["status"], "confirmed_absent")
        self.assertTrue(rec["decision"]["retry_authorized"])
        self.assertTrue(monitor.has_uncertain_actions())
        self.assertFalse(monitor.has_reconcilable_actions())
        obs2, _ = monitor.execute_side_effect(
            tool_name="calendar.create_event",
            arguments=args,
            tool_fn=lambda: injector.invoke(
                "calendar.create_event", lambda: calendar.create_event(**args)
            ),
            state_provider=get_state,
            has_read_tools=False,
        )
        self.assertTrue(obs2["ok"])
        self.assertFalse(monitor.has_uncertain_actions())
        self.assertFalse(monitor.has_reconcilable_actions())

        # Failed reconciliation keeps uncertainty without exposing another query.
        reset_state()
        monitor_fail = GenericSideEffectMonitor(enable_recovery=True, require_read_before_write=False)
        injector_fail = MultiToolFaultInjector(failure_phase="reconciliation_failed", fail_on_call=1)
        obs_f, _ = monitor_fail.execute_side_effect(
            tool_name="calendar.create_event",
            arguments=args,
            tool_fn=lambda: injector_fail.invoke(
                "calendar.create_event", lambda: calendar.create_event(**args)
            ),
            state_provider=get_state,
            has_read_tools=False,
        )
        self.assertTrue(monitor_fail.has_reconcilable_actions())
        rec_f = monitor_fail.reconcile_action_state(
            obs_f["action_id"],
            lambda: injector_fail.read_state_for_reconciliation(get_state),
        )
        self.assertEqual(rec_f["code"], "reconciliation_failed")
        self.assertTrue(monitor_fail.has_uncertain_actions())
        self.assertFalse(monitor_fail.has_reconcilable_actions())

        # A committed write also stops needing reconciliation once confirmed.
        reset_state()
        monitor_present = GenericSideEffectMonitor(enable_recovery=True, require_read_before_write=False)
        injector_present = MultiToolFaultInjector(failure_phase="after_write", fail_on_call=1)
        obs_p, _ = monitor_present.execute_side_effect(
            tool_name="calendar.create_event",
            arguments=args,
            tool_fn=lambda: injector_present.invoke(
                "calendar.create_event", lambda: calendar.create_event(**args)
            ),
            state_provider=get_state,
            has_read_tools=False,
        )
        self.assertTrue(monitor_present.has_reconcilable_actions())
        rec_p = monitor_present.reconcile_action_state(obs_p["action_id"], get_state)
        self.assertEqual(rec_p["reconciliation"]["status"], "confirmed_present")
        self.assertFalse(monitor_present.has_uncertain_actions())
        self.assertFalse(monitor_present.has_reconcilable_actions())

    def test_run_full_workbench_task_dynamically_exposes_reconcile_tool(self):
        from src.tools.state import get_state, reset_state

        tools = resolve_task_tools(["email"])
        email_args = {"recipient": "sam@atlas.com", "subject": "Hi", "body": "Hello"}
        plan = {
            "goal": "Send email",
            "read_steps": ["Search emails"],
            "condition_to_check": "none",
            "expected_write_tools": ["email.send_email"],
            "is_conditional": False,
            "subgoals": [
                {"id": "read", "kind": "read", "tool_hint": "email.search_emails", "description": "Search emails", "depends_on": []},
                {"id": "write", "kind": "write", "tool_hint": "email.send_email", "description": "Send email", "depends_on": ["read"]},
            ],
        }
        for method in ("improved_2_v2", "improved_3"):
            with self.subTest(method=method):
                reset_state()
                before_count = len(get_state().emails)
                injector = MultiToolFaultInjector(failure_phase="before_write", fail_on_call=1)
                seen_reconcile_exposed = []
                scripted_responses = [
                    {"content": "", "tool_calls": [{"id": "c1", "name": "email_search_emails", "arguments": {"query": "test"}}]},
                    {"content": "", "tool_calls": [{"id": "c2", "name": "email_send_email", "arguments": email_args}]},
                    {"content": "", "tool_calls": [{"id": "c3", "name": "reconcile_action_state", "arguments": {"action_id": "act_001"}}]},
                    {"content": "", "tool_calls": [{"id": "c4", "name": "email_send_email", "arguments": email_args}]},
                    {"content": "Done.", "tool_calls": []},
                ]

                def fake_llm(route, system_prompt, messages, tools_schema, temperature):
                    names = [item["function"]["name"] for item in tools_schema]
                    seen_reconcile_exposed.append("reconcile_action_state" in names)
                    return scripted_responses[len(seen_reconcile_exposed) - 1], 0

                with (
                    patch("src.evals.agent.resolve_route", return_value=object()),
                    patch("workbench_full_agents._generate_general_plan", return_value=plan),
                    patch("workbench_full_agents._generate_dynamic_subgoal_plan", return_value=plan),
                    patch("workbench_full_agents._call_structured_safe", side_effect=fake_llm),
                ):
                    res = run_full_workbench_task(
                        method=method,
                        model_name="fake-model",
                        tools=tools,
                        task="Send an email to sam@atlas.com",
                        datetime_prefix="Today's date is Thursday, 2023-11-30.",
                        fault_injector=injector,
                    )
                self.assertEqual(seen_reconcile_exposed, [False, False, True, False, False])
                self.assertTrue(res["framework_success"])
                self.assertEqual(res["reconciliation_calls"], 1)
                self.assertEqual(res["admitted_side_effect_calls"], 2)
                self.assertEqual(len(res["function_calls"]), 2)
                self.assertEqual(len(res["mutating_function_calls"]), 1)
                self.assertEqual(len(get_state().emails), before_count + 1)

    def test_run_full_workbench_task_preserves_trace_on_llm_error(self):
        from src.evals.agent import AGENT_STOPPED_MESSAGE
        from src.tools.state import get_state, reset_state

        tools = resolve_task_tools(["email"])
        for method in ("baseline", "improved_1", "improved_2_v2", "improved_3"):
            for completed_calls in (1, 2):
                with self.subTest(method=method, completed_calls=completed_calls):
                    reset_state()
                    before_count = len(get_state().emails)
                    responses = [
                        ({"content": "", "tool_calls": [{"id": "c1", "name": "email_search_emails", "arguments": {"query": "test"}}]}, 1),
                    ]
                    if completed_calls == 2:
                        responses.append(({
                            "content": "",
                            "tool_calls": [{"id": "c2", "name": "email_send_email", "arguments": {
                                "recipient": "sam@atlas.com", "subject": "Hi", "body": "Hello",
                            }}],
                        }, 0))
                    responses.append(RuntimeError("Context size has been exceeded."))
                    plan = {
                        "goal": "Check emails",
                        "read_steps": ["Search emails"],
                        "condition_to_check": "none",
                        "expected_write_tools": [],
                        "is_conditional": False,
                        "subgoals": [],
                    }
                    with (
                        patch("src.evals.agent.resolve_route", return_value=object()),
                        patch("workbench_full_agents._generate_general_plan", return_value=plan),
                        patch("workbench_full_agents._generate_dynamic_subgoal_plan", return_value=plan),
                        patch("workbench_full_agents._call_structured_safe", side_effect=responses),
                    ):
                        res = run_full_workbench_task(
                            method=method,
                            model_name="fake-model",
                            tools=tools,
                            task="Check emails and send a message to sam@atlas.com",
                            datetime_prefix="Today's date is Thursday, 2023-11-30.",
                        )
                    self.assertFalse(res["framework_success"])
                    self.assertEqual(res["error"], "RuntimeError: Context size has been exceeded.")
                    self.assertEqual(res["output"], AGENT_STOPPED_MESSAGE)
                    self.assertEqual(len(res["steps"]), completed_calls + 1)
                    self.assertEqual(res["steps"][0]["action"], "email.search_emails")
                    self.assertEqual(res["steps"][-1]["action"], "llm_error")
                    self.assertEqual(res["steps"][-1]["observation"], res["error"])
                    self.assertEqual(res["agent_steps"], completed_calls + 1)
                    self.assertEqual(len(res["function_calls"]), completed_calls)
                    self.assertEqual(len(res["mutating_function_calls"]), completed_calls - 1)
                    self.assertEqual(res["read_tool_calls"], 1)
                    self.assertEqual(res["admitted_side_effect_calls"], completed_calls - 1)
                    self.assertEqual(res["parse_errors"], 1)
                    self.assertEqual(len(get_state().emails), before_count + completed_calls - 1)
                    self.assertEqual(len(res["final_state_snapshot"]["emails"]), len(get_state().emails))
                    if completed_calls == 2:
                        self.assertEqual(res["steps"][1]["action"], "email.send_email")
                        self.assertEqual(
                            len(res["monitor_decisions"]), int(method != "baseline")
                        )
                        if method != "baseline":
                            self.assertTrue(res["monitor_decisions"][0]["allowed"])


    def test_v2_blocks_ungrounded_read_and_write_emails_without_subgoal_tracker(self):
        from src.tools import email
        from src.tools.state import get_state

        facts = VerifiedFactStore("Check if kofi has overdue tasks")
        monitor = GenericSideEffectMonitor(enable_recovery=True, fact_store=facts)
        for tool_name, arguments in (
            ("project_management.search_tasks", {"assigned_to_email": "kofi@example.com"}),
            ("customer_relationship_manager.search_customers", {"assigned_to_email": "admin@example.com"}),
            ("email.search_emails", {"query": "kofi@example.com"}),
            ("calendar.search_events", {"query": "kofi@example.com"}),
        ):
            with self.subTest(tool=tool_name):
                self.assertEqual(
                    monitor.check_read_arguments(tool_name, arguments)["reason"],
                    "ungrounded_read_email_argument",
                )
                self.assertIsNone(
                    GenericSideEffectMonitor().check_read_arguments(tool_name, arguments)
                )
        self.assertEqual(monitor.read_call_count, 0)
        self.assertEqual(monitor.blocked_side_effect_calls, 0)
        self.assertIsNone(monitor.check_read_arguments("email.search_emails", {"query": "Kofi"}))
        self.assertIsNone(monitor.check_read_arguments(
            "customer_relationship_manager.search_customers", {"customer_email": "customer@example.com"}
        ))
        facts.ingest_read_observation(
            "company_directory.find_email_address", '["kofi.mensah@atlas.com"]'
        )
        self.assertIsNone(monitor.check_read_arguments(
            "project_management.search_tasks", {"assigned_to_email": "KOFI.MENSAH@ATLAS.COM"}
        ))
        monitor.record_read()
        arguments = {"recipient": "kofi.mensah@atlas.com", "subject": "Hi", "body": "Test"}
        result, admitted = monitor.execute_side_effect(
            tool_name="email.send_email", arguments=arguments,
            tool_fn=lambda: email.send_email(**arguments), state_provider=get_state,
        )
        self.assertTrue(admitted)
        self.assertTrue(result["ok"])
        blocked_tool = Mock()
        result, admitted = monitor.execute_side_effect(
            tool_name="customer_relationship_manager.add_customer",
            arguments={"customer_name": "Client", "assigned_to_email": "admin@example.com"},
            tool_fn=blocked_tool, state_provider=get_state,
        )
        self.assertFalse(admitted)
        self.assertEqual(result["reason"], "ungrounded_email_argument")
        blocked_tool.assert_not_called()

    def test_free_slot_calendar_guard_requires_unfiltered_search_on_target_date(self):
        from src.tools import calendar
        from src.tools.state import get_state

        facts = VerifiedFactStore("Book a free slot with kofi.mensah@atlas.com")
        monitor = GenericSideEffectMonitor(
            enable_recovery=True, fact_store=facts, require_calendar_check_for_free_slot=True
        )
        monitor.record_read()
        arguments = {
            "event_name": "Sync", "participant_email": "kofi.mensah@atlas.com",
            "event_start": "2023-12-01 13:00:00", "duration": "30",
        }
        blocked_tool = Mock()
        for search_args in (
            {"query": "Update on Jessie", "time_min": "2023-12-01 09:00:00", "time_max": "2023-12-01 18:00:00"},
            {"query": "", "time_min": "2023-11-30 00:00:00", "time_max": "2023-11-30 23:59:59"},
            {"query": "", "time_min": "2023-12-01 09:00:00", "time_max": "2023-12-01 18:00:00"},
            {"query": ""},
            {"query": "", "time_min": "invalid", "time_max": "2023-12-01 23:59:59"},
            {"query": "", "time_min": "2023-12-02", "time_max": "2023-12-01"},
            {"query": "", "time_min": "2023-01-01", "time_max": "2024-01-01"},
        ):
            with self.subTest(search_args=search_args):
                facts.ingest_read_observation("calendar.search_events", "[]", arguments=search_args)
                result, admitted = monitor.execute_side_effect(
                    tool_name="calendar.create_event", arguments=arguments,
                    tool_fn=blocked_tool, state_provider=get_state,
                )
                self.assertFalse(admitted)
                self.assertEqual(result["reason"], "calendar_availability_not_checked")
                self.assertEqual(result["target_date"], "2023-12-01")
                self.assertIn('query=""', result["hint"])
        blocked_tool.assert_not_called()
        full_day = {"query": "", "time_min": "2023-12-01 00:00:00", "time_max": "2023-12-01 23:59:59"}
        facts.ingest_read_observation("calendar.search_events", "Error calling calendar.search_events: invalid range", arguments=full_day)
        self.assertFalse(facts.has_checked_calendar_date("2023-12-01"))
        facts.ingest_read_observation("calendar.search_events", "[]", arguments=full_day)
        result, admitted = monitor.execute_side_effect(
            tool_name="calendar.create_event", arguments=arguments,
            tool_fn=lambda: calendar.create_event(**arguments), state_provider=get_state,
        )
        self.assertTrue(admitted)
        self.assertTrue(result["ok"])
        self.assertEqual(facts.summary()["calendar_full_day_dates_checked"], ["2023-11-30", "2023-12-01"])
        self.assertFalse(facts.has_checked_calendar_date(""))
        legacy = VerifiedFactStore()
        legacy.ingest_read_observation("calendar.search_events", "[]")
        self.assertTrue(legacy.has_checked_calendar_date("2024-01-01"))

    def test_format_calendar_observation_feedback_empty_query_and_free_slots(self):
        from src.tools import calendar

        feedback = _format_calendar_observation_feedback({"query": "event"}, "[]")
        self.assertIn('query=""', feedback)
        self.assertIn("event_name or participant_email", feedback)
        search_args = {"query": "", "time_min": "2023-12-01 00:00:00", "time_max": "2023-12-01 23:59:59"}
        observation = calendar.search_events(**search_args)
        feedback = _format_calendar_observation_feedback(search_args, observation)
        self.assertIn(
            "Busy: 09:00-13:00, 13:30-14:00, 14:30-15:00 | Free (09:00-18:00): "
            "13:00-13:30 (30m), 14:00-14:30 (30m), 15:00-18:00 (180m)", feedback,
        )
        self.assertIn("Based only on returned events", feedback)
        for invalid in (
            "not JSON", "{}", "[]", '[{"event_start":"invalid","duration":"30"}]',
            '[{"event_start":"2023-12-01 09:00:00","duration":"inf"}]',
            '[{"event_start":"9999-12-31 09:00:00","duration":"999999999999"}]',
            '[{"event_start":"2023-12-01T09:00:00+01:00","duration":"30"}]',
            '[{"event_start":"2023-12-01 23:00:00","duration":"120"}]',
            '[{"event_start":"2023-12-01 09:00:00","duration":"30"},'
            '{"event_start":"2023-12-02 09:00:00","duration":"30"}]',
        ):
            with self.subTest(observation=invalid):
                self.assertIsNone(_format_calendar_observation_feedback(search_args, invalid))
        self.assertIsNone(_format_calendar_observation_feedback({"query": "event"}, observation))
        # Adjacent/overlapping and out-of-hours events merge, and free time is clipped.
        events = [
            {"event_start": "2024-02-29 08:00:00", "duration": "120"},
            {"event_start": "2024-02-29 10:00:00", "duration": "30"},
            {"event_start": "2024-02-29 10:15:00", "duration": "45"},
            {"event_start": "2024-02-29 17:00:00", "duration": "120"},
        ]
        feedback = _format_calendar_observation_feedback({"query": ""}, json.dumps(events))
        self.assertIn("Busy: 08:00-11:00, 17:00-19:00", feedback)
        self.assertIn("Free (09:00-18:00): 11:00-17:00 (360m)", feedback)

    def test_run_full_workbench_task_v2_enforces_grounding_without_subgoal_progress(self):
        from src.tools import calendar
        from src.tools.state import get_state

        tools = resolve_task_tools(["email", "calendar", "company_directory"])
        before_count = len(get_state().emails)
        search_args = {"query": "", "time_min": "2023-12-01 00:00:00", "time_max": "2023-12-01 23:59:59"}
        raw_calendar = calendar.search_events(**search_args)
        calls = [
            ("email_search_emails", {"query": "kofi@example.com"}),
            ("calendar_search_events", search_args),
            ("email_send_email", {"recipient": "kofi@example.com", "subject": "Hi", "body": "Test"}),
            ("company_directory_find_email_address", {"name": "kofi"}),
            ("email_send_email", {"recipient": "kofi.mensah@atlas.com", "subject": "Hi", "body": "Test"}),
        ]
        captured_messages = []

        def fake_llm(route, system_prompt, messages, tools_schema, temperature):
            captured_messages[:] = json.loads(json.dumps(messages))
            index = sum(message["role"] == "assistant" for message in messages)
            if index == len(calls):
                return {"content": "Done.", "tool_calls": []}, 0
            name, arguments = calls[index]
            return {"content": "", "tool_calls": [{"id": f"c{index}", "name": name, "arguments": arguments}]}, 0

        with (
            patch("src.evals.agent.resolve_route", return_value=object()),
            patch("workbench_full_agents._generate_general_plan", return_value={}) as general_plan,
            patch("workbench_full_agents._generate_dynamic_subgoal_plan") as dynamic_plan,
            patch("workbench_full_agents.SubgoalStateTracker") as tracker,
            patch("workbench_full_agents._call_structured_safe", side_effect=fake_llm),
        ):
            result = run_full_workbench_task(
                method="improved_2_v2", model_name="fake-model", tools=tools,
                task="Check the calendar and send Kofi an email.",
                datetime_prefix="Today's date is Thursday, 2023-11-30.",
            )
        general_plan.assert_called_once()
        dynamic_plan.assert_not_called()
        tracker.assert_not_called()
        self.assertTrue(result["framework_success"])
        self.assertIsNone(result["subgoal_state"])
        self.assertIn("kofi.mensah@atlas.com", result["verified_facts"]["verified_emails"])
        self.assertNotIn("kofi@example.com", result["verified_facts"]["verified_emails"])
        self.assertEqual(result["blocked_side_effect_calls"], 1)
        self.assertEqual(result["read_tool_calls"], 2)
        self.assertEqual(len(result["function_calls"]), 3)
        self.assertEqual(len(result["mutating_function_calls"]), 1)
        self.assertEqual(len(get_state().emails), before_count + 1)
        self.assertEqual(json.loads(result["steps"][0]["observation"])["reason"], "ungrounded_read_email_argument")
        self.assertEqual(json.loads(result["steps"][2]["observation"])["reason"], "ungrounded_email_argument")
        self.assertEqual(result["steps"][1]["observation"], raw_calendar)
        tool_messages = [message for message in captured_messages if message["role"] == "tool"]
        self.assertIn("[Schedule Summary", tool_messages[1]["content"])
        for index, message in enumerate(tool_messages):
            self.assertNotIn("[Subgoal Progress]", message["content"])
            if index != 1:
                self.assertNotIn("[Schedule Summary", message["content"])


if __name__ == "__main__":
    unittest.main()
