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
    _build_branched_plan_response_format,
    _extract_exclusive_branch_tools,
    _extract_tool_property_orders,
    _compact_earlier_tool_content,
    _compact_messages_for_context_budget,
    _estimate_message_chars,
    _format_calendar_observation_feedback,
    _format_crm_pagination_feedback,
    _generate_general_plan,
    _has_shared_exclusive_email_branch,
    _truncate_observation_for_llm,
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


    def test_extract_exclusive_branch_tools_handles_disjoint_shared_and_non_exclusive_plans(self):
        plan = {
            "mutually_exclusive_branches": True,
            "if_condition_true_tools": ["project_management.create_task"],
            "if_condition_false_tools": ["email.send_email"],
        }
        self.assertEqual(_extract_exclusive_branch_tools(plan),
                         ({"project_management.create_task"}, {"email.send_email"}))
        self.assertEqual(_extract_exclusive_branch_tools({
            **plan, "if_condition_true_tools": ["calendar_create_event", "email.send_email"],
        }), ({"calendar.create_event"}, set()))
        for override in (
            {"mutually_exclusive_branches": False},
            {"mutually_exclusive_branches": "false"},
            {"if_condition_false_tools": []},
            {"if_condition_true_tools": []},
            {"if_condition_true_tools": ["email.send_email"]},
            {"if_condition_true_tools": "project_management.create_task"},
        ):
            with self.subTest(override=override):
                self.assertIsNone(_extract_exclusive_branch_tools({**plan, **override}))
        self.assertIsNone(_extract_exclusive_branch_tools(None))
        # Shared tools stay available on either side of an exclusive tool.
        monitor = GenericSideEffectMonitor(
            require_read_before_write=False,
            exclusive_branch_tools=({"calendar.create_event"}, set()),
        )
        monitor._commit_branch_for_tool("email.send_email")
        self.assertIsNone(monitor.committed_branch)
        monitor._commit_branch_for_tool("calendar.create_event")
        self.assertIsNone(monitor._branch_for_tool("email.send_email"))

    def test_monitor_exclusive_branch_lock_blocks_opposite_branch_after_commit(self):
        from src.tools import email, project_management
        from src.tools.state import get_state, reset_state

        task_args = {
            "task_name": "Follow up", "assigned_to_email": "kofi.mensah@atlas.com",
            "list_name": "Backlog", "due_date": "2023-12-08", "board": "Front end",
        }
        email_args = {"recipient": "kofi.mensah@atlas.com", "subject": "Hi", "body": "Test"}
        for phase in ("blocked", "rejected", "normal", "after_write", "before_write"):
            with self.subTest(phase=phase):
                reset_state()
                before_emails = len(get_state().emails)
                before_tasks = len(get_state().project_tasks)
                monitor = GenericSideEffectMonitor(
                    enable_recovery=True,
                    exclusive_branch_tools=({"project_management.create_task"}, {"email.send_email"}),
                )
                monitor.record_read()
                args = dict(task_args)
                if phase == "blocked":
                    args["task_name"] = ""
                elif phase == "rejected":
                    args["board"] = "Unknown"
                injector = MultiToolFaultInjector(
                    failure_phase=phase if phase.endswith("_write") else None,
                    target_tool="project_management.create_task",
                )
                result, admitted = monitor.execute_side_effect(
                    tool_name="project_management.create_task", arguments=args,
                    tool_fn=lambda: injector.invoke(
                        "project_management.create_task", lambda: project_management.create_task(**args)
                    ), state_provider=get_state,
                )
                if phase in {"after_write", "before_write"}:
                    self.assertEqual(result["code"], "action_outcome_unknown")
                    self.assertIsNone(monitor.committed_branch)
                    reconciliation = monitor.reconcile_action_state(result["action_id"], get_state)
                    expected = "confirmed_present" if phase == "after_write" else "confirmed_absent"
                    self.assertEqual(reconciliation["reconciliation"]["status"], expected)
                    if phase == "before_write":
                        self.assertIsNone(monitor.committed_branch)
                        result, admitted = monitor.execute_side_effect(
                            tool_name="project_management.create_task", arguments=args,
                            tool_fn=lambda: project_management.create_task(**args), state_provider=get_state,
                        )
                        self.assertTrue(admitted)
                        self.assertTrue(result["ok"])
                committed = phase not in {"blocked", "rejected"}
                if not committed:
                    self.assertEqual(result["code"], "blocked" if phase == "blocked" else "tool_rejected")
                self.assertEqual(monitor.committed_branch, "true" if committed else None)
                email_tool = Mock(side_effect=lambda: email.send_email(**email_args))
                result, admitted = monitor.execute_side_effect(
                    tool_name="email.send_email", arguments=email_args,
                    tool_fn=email_tool, state_provider=get_state,
                )
                self.assertEqual(admitted, not committed)
                if committed:
                    self.assertEqual(result["reason"], "mutually_exclusive_branch_already_taken")
                    email_tool.assert_not_called()
                else:
                    self.assertTrue(result["ok"])
                    self.assertEqual(monitor.committed_branch, "false")
                self.assertEqual(len(get_state().emails), before_emails + int(not committed))
                self.assertEqual(len(get_state().project_tasks), before_tasks + int(committed))

    def test_format_crm_pagination_feedback_only_triggers_at_page_cap(self):
        for observation in (json.dumps([{}] * 4), "[]", "not JSON", "{}", "null"):
            with self.subTest(observation=observation):
                self.assertIsNone(_format_crm_pagination_feedback(observation))
        feedback = _format_crm_pagination_feedback(json.dumps([{}] * 5))
        self.assertIn("re-run customer_relationship_manager.search_customers", feedback)
        self.assertIn("exact task criteria", feedback)
        self.assertIn("fewer than 5", feedback)
        mixed = json.dumps([{"status": "Lead"}, {"status": "Won"}])
        feedback = _format_crm_pagination_feedback(mixed)
        self.assertIn("[CRM Result Summary]", feedback)
        self.assertIn("Lead=1, Won=1", feedback)
        self.assertIsNone(_format_crm_pagination_feedback(mixed, arguments={"status": "Lead"}))

    def test_run_full_workbench_task_v2_crm_batch_reminder_and_branch_lock(self):
        from src.tools import customer_relationship_manager as crm
        from src.tools.state import get_state, reset_state

        def scripted_run(method, tools, task, plan, calls):
            captured = {}

            def fake_llm(route, system_prompt, messages, tools_schema, temperature):
                captured["prompt"] = system_prompt
                captured["messages"] = json.loads(json.dumps(messages))
                index = sum(m["role"] == "assistant" for m in messages)
                if index == len(calls):
                    return {"content": "Done.", "tool_calls": []}, 0
                name, args = calls[index]
                return {"content": "", "tool_calls": [{"id": f"c{index}", "name": name, "arguments": args}]}, 0

            with (
                patch("src.evals.agent.resolve_route", return_value=object()),
                patch("workbench_full_agents._generate_general_plan", return_value=plan) as planner,
                patch("workbench_full_agents._generate_dynamic_subgoal_plan") as dynamic_planner,
                patch("workbench_full_agents.SubgoalStateTracker") as tracker,
                patch("workbench_full_agents._call_structured_safe", side_effect=fake_llm),
            ):
                result = run_full_workbench_task(
                    method=method, model_name="fake-model", tools=tools, task=task,
                    datetime_prefix="Today's date is Thursday, 2023-11-30.",
                )
            self.assertEqual(planner.call_args.kwargs["use_branched_schema"], method == "improved_2_v2")
            dynamic_planner.assert_not_called()
            tracker.assert_not_called()
            self.assertIsNone(result["subgoal_state"])
            return result, [m for m in captured["messages"] if m["role"] == "tool"], captured["prompt"]

        search_args = {"status": "Lead", "assigned_to_email": "nadia.moreau@atlas.com"}
        raw_page = crm.search_customers(**search_args)
        page = json.loads(raw_page)
        self.assertEqual(len(page), 5)
        before_count = len(get_state().crm_data)
        calls = [("customer_relationship_manager_search_customers", search_args)]
        calls += [("customer_relationship_manager_delete_customer", {"customer_id": row["customer_id"]}) for row in page]
        calls += [("customer_relationship_manager_search_customers", search_args)]
        result, messages, _ = scripted_run(
            "improved_2_v2", resolve_task_tools(["crm"]),
            "Delete all leads assigned to nadia.moreau@atlas.com", {}, calls,
        )
        self.assertIn("per-call cap of 5", messages[0]["content"])
        self.assertIn("modified all 5 customers", messages[5]["content"])
        self.assertNotIn("Note:", messages[6]["content"])
        self.assertLess(len(json.loads(result["steps"][6]["observation"])), 5)
        self.assertEqual(result["steps"][0]["observation"], raw_page)
        self.assertTrue(all("Note:" not in step["observation"] for step in result["steps"]))
        self.assertTrue(all("[Subgoal Progress]" not in message["content"] for message in messages))
        self.assertEqual(len(get_state().crm_data), before_count - 5)

        plan = {
            "goal": "Create a task or send an email", "read_steps": [], "condition_to_check": "tasks exist",
            "mutually_exclusive_branches": True,
            "if_condition_true_tools": ["project_management.create_task"],
            "if_condition_false_tools": ["email.send_email"],
        }
        calls = [
            ("project_management_search_tasks", {"assigned_to_email": "kofi.mensah@atlas.com"}),
            ("project_management_create_task", {
                "task_name": "Follow up", "assigned_to_email": "kofi.mensah@atlas.com",
                "list_name": "Backlog", "due_date": "2023-12-08", "board": "Front end",
            }),
            ("email_send_email", {"recipient": "kofi.mensah@atlas.com", "subject": "Hi", "body": "Test"}),
        ]
        for method in ("improved_2_v2", "improved_1"):
            with self.subTest(method=method):
                reset_state()
                before_emails = len(get_state().emails)
                result, _, prompt = scripted_run(
                    method, resolve_task_tools(["project_management", "email"]),
                    "Check kofi.mensah@atlas.com's tasks; create a task if needed, otherwise send an email.",
                    plan, calls,
                )
                self.assertTrue(result["framework_success"])
                expected_blocks = int(method == "improved_2_v2")
                self.assertEqual(result["blocked_side_effect_calls"], expected_blocks)
                self.assertEqual(len(get_state().emails), before_emails + 1 - expected_blocks)
                guidance = prompt.split("Structured Plan:")[0]
                if expected_blocks:
                    self.assertEqual(result["monitor_decisions"][-1]["reason"], "mutually_exclusive_branch_already_taken")
                    self.assertIn("if_condition_true_tools and if_condition_false_tools", guidance)
                else:
                    self.assertNotIn("if_condition_true_tools", guidance)

        # Exercise the real planner request construction and safe fallback offline.
        route = Mock(api_key="fake", base_url="http://fake", model_id="fake", supports_temperature=True)
        response = Mock()
        response.choices = [Mock(message=Mock(content="not JSON"))]
        for branched in (False, True):
            with (
                self.subTest(planner_schema=branched),
                patch("src.evals.agent._get_openai_client", return_value=object()),
                patch("src.evals.agent._create_with_deadline", return_value=response) as create,
            ):
                fallback = _generate_general_plan(
                    route, "Choose an action", resolve_task_tools(["email"]), "Runtime date",
                    use_branched_schema=branched,
                )
                kwargs = create.call_args.kwargs
                self.assertEqual(kwargs["max_tokens"], 1024)
                self.assertEqual(kwargs["response_format"]["json_schema"]["name"],
                                 "WorkBenchBranchedPlan" if branched else "WorkBenchGeneralPlan")
                if branched:
                    self.assertIs(fallback["mutually_exclusive_branches"], False)
                    self.assertEqual(fallback["if_condition_false_tools"], [])
                else:
                    self.assertIn("expected_write_tools", fallback)


        from workbench_full_agents import _call_structured_safe

        response.choices = [Mock(message=Mock(content="Done.", tool_calls=[]))]
        with (
            patch("src.evals.agent._get_openai_client", return_value=object()),
            patch("src.evals.agent._create_with_deadline", return_value=response) as create,
        ):
            _call_structured_safe(route, "Fixed system prompt", [], [], 0.0)
            self.assertEqual(create.call_args.kwargs["max_tokens"], 2048)

    def test_build_branched_plan_response_format_constrains_write_tool_enums(self):
        write_tools = ["email.send_email", "customer_relationship_manager.delete_customer"]
        response_format = _build_branched_plan_response_format(write_tools)
        props = response_format["json_schema"]["schema"]["properties"]
        for branch in ("if_condition_true_tools", "if_condition_false_tools"):
            self.assertEqual(props[branch]["items"]["enum"], write_tools)
            self.assertNotIn("customer_relationship_manager.search_customers", props[branch]["items"]["enum"])
        props["if_condition_true_tools"]["items"]["enum"].append("changed")
        self.assertEqual(props["if_condition_false_tools"]["items"]["enum"], write_tools)
        self.assertEqual(len(write_tools), 2)
        empty = _build_branched_plan_response_format([])["json_schema"]["schema"]["properties"]
        for branch in ("if_condition_true_tools", "if_condition_false_tools"):
            self.assertNotIn("enum", empty[branch]["items"])
        self.assertEqual(_build_branched_plan_response_format(write_tools)["json_schema"]["schema"]["properties"]
                         ["if_condition_true_tools"]["items"]["enum"], write_tools)

    def test_monitor_blocks_crm_non_lead_status_mismatch_from_observations(self):
        from src.tools import customer_relationship_manager as crm
        from src.tools.state import get_state

        facts = VerifiedFactStore()
        facts.ingest_read_observation("customer_relationship_manager.search_customers", json.dumps([
            {"customer_id": "00000084", "status": "Qualified"},
            {"customer_id": "00000133", "status": "Lead"},
        ]))
        for observation in ("not JSON", "{}", "[]", '[null, {}, {"customer_id":"missing_status"}]'):
            facts.ingest_read_observation("customer_relationship_manager.search_customers", observation)
        self.assertEqual(facts.verified_customer_statuses,
                         {"00000084": "Qualified", "00000133": "Lead"})
        monitor = GenericSideEffectMonitor(fact_store=facts, required_crm_target_status="Lead")
        monitor.record_read()
        before_count = len(get_state().crm_data)
        for tool_name, arguments in (
            ("customer_relationship_manager.delete_customer", {"customer_id": "00000084"}),
            ("customer_relationship_manager.update_customer", {"customer_id": "00000084", "field": "notes", "new_value": "Changed"}),
        ):
            with self.subTest(tool_name=tool_name):
                tool = Mock()
                observation, admitted = monitor.execute_side_effect(
                    tool_name=tool_name, arguments=arguments, tool_fn=tool, state_provider=get_state,
                )
                self.assertFalse(admitted)
                self.assertEqual(observation["reason"], "customer_status_mismatch")
                self.assertEqual(observation["observed_status"], "Qualified")
                self.assertIn('status="Lead"', observation["hint"])
                tool.assert_not_called()
        update = {"customer_id": "00000084", "field": "status", "new_value": "Lead"}
        observation, admitted = monitor.execute_side_effect(
            tool_name="customer_relationship_manager.update_customer", arguments=update,
            tool_fn=lambda: crm.update_customer(**update), state_provider=get_state,
        )
        self.assertTrue(admitted)
        self.assertTrue(observation["ok"])
        self.assertEqual(get_state().crm_data.loc[get_state().crm_data["customer_id"] == "00000084", "status"].iloc[0], "Lead")
        observation, admitted = monitor.execute_side_effect(
            tool_name="customer_relationship_manager.delete_customer", arguments={"customer_id": "00000133"},
            tool_fn=lambda: crm.delete_customer("00000133"), state_provider=get_state,
        )
        self.assertTrue(admitted)
        self.assertTrue(observation["ok"])
        self.assertEqual(len(get_state().crm_data), before_count - 1)

    def test_monitor_single_email_per_recipient_in_shared_exclusive_branch(self):
        from src.tools import email
        from src.tools.state import get_state, reset_state

        plan = {
            "mutually_exclusive_branches": True,
            "if_condition_true_tools": ["calendar.create_event", "email.send_email"],
            "if_condition_false_tools": ["email.send_email"],
        }
        self.assertTrue(_has_shared_exclusive_email_branch(plan))
        for invalid in (None, {**plan, "mutually_exclusive_branches": False},
                        {**plan, "if_condition_false_tools": []},
                        {**plan, "if_condition_false_tools": ["calendar.create_event"]}):
            self.assertFalse(_has_shared_exclusive_email_branch(invalid))
        arguments = {"recipient": "kofi.mensah@atlas.com", "subject": "Branch one", "body": "First message"}
        for phase in (None, "before_write", "after_write"):
            with self.subTest(phase=phase):
                reset_state()
                before_count = len(get_state().emails)
                monitor = GenericSideEffectMonitor(enable_recovery=True, single_email_per_recipient=True)
                monitor.record_read()
                injector = MultiToolFaultInjector(failure_phase=phase, target_tool="email.send_email")
                observation, admitted = monitor.execute_side_effect(
                    tool_name="email.send_email", arguments=arguments,
                    tool_fn=lambda: injector.invoke("email.send_email", lambda: email.send_email(**arguments)),
                    state_provider=get_state,
                )
                self.assertTrue(admitted)
                if phase:
                    self.assertEqual(observation["code"], "action_outcome_unknown")
                    self.assertEqual(monitor._confirmed_email_recipients, set())
                    result = monitor.reconcile_action_state(observation["action_id"], get_state)
                    expected = "confirmed_absent" if phase == "before_write" else "confirmed_present"
                    self.assertEqual(result["reconciliation"]["status"], expected)
                    if phase == "before_write":
                        self.assertEqual(monitor._confirmed_email_recipients, set())
                        observation, admitted = monitor.execute_side_effect(
                            tool_name="email.send_email", arguments=arguments,
                            tool_fn=lambda: email.send_email(**arguments), state_provider=get_state,
                        )
                        self.assertTrue(admitted)
                        self.assertTrue(observation["ok"])
                self.assertEqual(len(get_state().emails), before_count + 1)
                rejected_tool = Mock()
                observation, admitted = monitor.execute_side_effect(
                    tool_name="email.send_email",
                    arguments={"recipient": " KOFI.MENSAH@ATLAS.COM ", "subject": "Opposite branch", "body": "Contradictory message"},
                    tool_fn=rejected_tool, state_provider=get_state,
                )
                self.assertFalse(admitted)
                self.assertEqual(observation["reason"], "exclusive_branch_email_already_sent")
                rejected_tool.assert_not_called()
                other = {**arguments, "recipient": "aisha.chen@atlas.com"}
                observation, admitted = monitor.execute_side_effect(
                    tool_name="email.send_email", arguments=other,
                    tool_fn=lambda: email.send_email(**other), state_provider=get_state,
                )
                self.assertTrue(admitted)
                self.assertTrue(observation["ok"])
                self.assertEqual(len(get_state().emails), before_count + 2)

        # Confirm that only the v2 factory enables this guard for a shared plan.
        for method in ("improved_2_v2", "improved_1"):
            with self.subTest(method=method):
                reset_state()
                before_count = len(get_state().emails)
                responses = [
                    ({"content": "", "tool_calls": [{"id": "read", "name": "email_search_emails", "arguments": {"query": "Kofi"}}]}, 0),
                    ({"content": "", "tool_calls": [{"id": "one", "name": "email_send_email", "arguments": arguments}]}, 0),
                    ({"content": "", "tool_calls": [{"id": "two", "name": "email_send_email", "arguments": {**arguments, "subject": "Second branch"}}]}, 0),
                    ({"content": "Done.", "tool_calls": []}, 0),
                ]
                with (
                    patch("src.evals.agent.resolve_route", return_value=object()),
                    patch("workbench_full_agents._generate_general_plan", return_value=plan),
                    patch("workbench_full_agents._call_structured_safe", side_effect=responses),
                ):
                    result = run_full_workbench_task(
                        method=method, model_name="fake", tools=resolve_task_tools(["email"]),
                        task="Email kofi.mensah@atlas.com using the matching alternative.", datetime_prefix="Runtime date",
                    )
                self.assertTrue(result["framework_success"])
                self.assertIsNone(result["subgoal_state"])
                self.assertEqual(result["blocked_side_effect_calls"], int(method == "improved_2_v2"))
                self.assertEqual(len(get_state().emails), before_count + (1 if method == "improved_2_v2" else 2))


    def test_monitor_blocks_redundant_reads_until_state_mutates(self):
        from src.tools import customer_relationship_manager as crm, email, project_management
        from src.tools.state import get_state, reset_state

        query = {"status": "Lead", "assigned_to_email": "nadia.moreau@atlas.com"}
        search = "customer_relationship_manager.search_customers"
        monitor = GenericSideEffectMonitor(block_redundant_reads=True)
        before = json.loads(crm.search_customers(**query))
        self.assertIsNone(monitor.check_read_arguments(search, query))
        monitor.record_read(search, query)
        self.assertEqual(monitor.check_read_arguments(search, query)["reason"], "redundant_read_without_state_change")
        self.assertIsNone(monitor.check_read_arguments(search, {**query, "status": "Won"}))
        blocked_tool = Mock()
        result, admitted = monitor.execute_side_effect(
            tool_name="email.send_email", arguments={"recipient": "kofi.mensah@atlas.com"},
            tool_fn=blocked_tool, state_provider=get_state,
        )
        self.assertFalse(admitted)
        blocked_tool.assert_not_called()
        task = {"task_name": "Test", "assigned_to_email": "kofi.mensah@atlas.com",
                "list_name": "Backlog", "due_date": "2023-12-08", "board": "Invalid board"}
        result, admitted = monitor.execute_side_effect(
            tool_name="project_management.create_task", arguments=task,
            tool_fn=lambda: project_management.create_task(**task), state_provider=get_state,
        )
        self.assertTrue(admitted)
        self.assertEqual(result["code"], "tool_rejected")
        self.assertEqual(monitor._state_mutation_version, 0)
        self.assertEqual(monitor.check_read_arguments(search, query)["reason"], "redundant_read_without_state_change")
        target_id = before[0]["customer_id"]
        result, admitted = monitor.execute_side_effect(
            tool_name="customer_relationship_manager.delete_customer", arguments={"customer_id": target_id},
            tool_fn=lambda: crm.delete_customer(target_id), state_provider=get_state,
        )
        self.assertTrue(admitted)
        self.assertTrue(result["ok"])
        self.assertEqual(monitor._state_mutation_version, 1)
        self.assertIsNone(monitor.check_read_arguments(search, query))
        after = json.loads(crm.search_customers(**query))
        self.assertNotIn(target_id, [row["customer_id"] for row in after])
        self.assertNotEqual(before, after)
        monitor.record_read(search, query)
        self.assertEqual(monitor.check_read_arguments(search, query)["reason"], "redundant_read_without_state_change")
        legacy = GenericSideEffectMonitor()
        legacy.record_read(search, query)
        self.assertIsNone(legacy.check_read_arguments(search, query))

        for phase in ("before_write", "after_write", "reconciliation_failed"):
            with self.subTest(phase=phase):
                reset_state()
                monitor = GenericSideEffectMonitor(enable_recovery=True, block_redundant_reads=True)
                monitor.record_read(search, query)
                injector = MultiToolFaultInjector(failure_phase=phase, target_tool="email.send_email")
                args = {"recipient": "kofi.mensah@atlas.com", "subject": "Hi", "body": "Test"}
                result, _ = monitor.execute_side_effect(
                    tool_name="email.send_email", arguments=args,
                    tool_fn=lambda: injector.invoke("email.send_email", lambda: email.send_email(**args)),
                    state_provider=get_state,
                )
                self.assertEqual(result["code"], "action_outcome_unknown")
                self.assertEqual(monitor._state_mutation_version, 0)
                self.assertIsNotNone(monitor.check_read_arguments(search, query))
                reconciliation = monitor.reconcile_action_state(
                    result["action_id"], lambda: injector.read_state_for_reconciliation(get_state)
                )
                if phase == "after_write":
                    self.assertEqual(reconciliation["reconciliation"]["status"], "confirmed_present")
                    self.assertEqual(monitor._state_mutation_version, 1)
                    self.assertIsNone(monitor.check_read_arguments(search, query))
                else:
                    self.assertEqual(monitor._state_mutation_version, 0)
                    self.assertIsNotNone(monitor.check_read_arguments(search, query))
                if phase == "before_write":
                    self.assertEqual(reconciliation["reconciliation"]["status"], "confirmed_absent")
                    result, _ = monitor.execute_side_effect(
                        tool_name="email.send_email", arguments=args,
                        tool_fn=lambda: email.send_email(**args), state_provider=get_state,
                    )
                    self.assertTrue(result["ok"])
                    self.assertEqual(monitor._state_mutation_version, 1)
                    self.assertIsNone(monitor.check_read_arguments(search, query))

        # Even unexpected or duplicate observed writes invalidate cached reads.
        for status in ("duplicate_present", "unexpected_present"):
            with self.subTest(reconciliation=status):
                reset_state()
                monitor = GenericSideEffectMonitor(enable_recovery=True, block_redundant_reads=True)
                monitor.record_read(search, query)
                args = {"recipient": "kofi.mensah@atlas.com", "subject": "Hi", "body": "Test"}
                injector = MultiToolFaultInjector(failure_phase="after_write", target_tool="email.send_email")

                def mutate():
                    if status == "duplicate_present":
                        email.send_email(**args)
                        return email.send_email(**args)
                    return email.send_email(**{**args, "recipient": "aisha.chen@atlas.com"})

                result, _ = monitor.execute_side_effect(
                    tool_name="email.send_email", arguments=args,
                    tool_fn=lambda: injector.invoke("email.send_email", mutate), state_provider=get_state,
                )
                reconciliation = monitor.reconcile_action_state(result["action_id"], get_state)
                self.assertEqual(reconciliation["reconciliation"]["status"], status)
                self.assertEqual(monitor._state_mutation_version, 1)
                self.assertIsNone(monitor.check_read_arguments(search, query))

    def test_monitor_read_guards_crm_status_and_analytics_date_leakage(self):
        facts = VerifiedFactStore("Find leads for nadia.moreau@atlas.com")
        dates = {"time_min": "2023-10-18", "time_max": "2023-11-30 00:00:00"}
        facts.ingest_read_observation("analytics.engaged_users_count", "{}", arguments=dates)
        for observation, arguments in (
            ("Error calling analytics.engaged_users_count: failed", {"time_min": "2024-01-01"}),
            ("Invalid date", {"time_min": "2024-02-01"}),
            ("{}", {"time_min": "invalid", "time_max": "2023-02-30"}),
            ("{}", None),
        ):
            facts.ingest_read_observation("analytics.engaged_users_count", observation, arguments=arguments)
        facts.ingest_read_observation("email.search_emails", "[]", arguments={"time_min": "2024-03-01"})
        self.assertEqual(facts.analytics_query_dates, {"2023-10-18", "2023-11-30"})
        monitor = GenericSideEffectMonitor(
            fact_store=facts, required_crm_target_status="Lead", block_crm_analytics_date_leakage=True,
        )
        search = "customer_relationship_manager.search_customers"
        query = {"assigned_to_email": "nadia.moreau@atlas.com"}
        self.assertEqual(monitor.check_read_arguments(search, query)["reason"], "missing_crm_status_filter")
        leaked = {**query, "follow_up_by_min": "2023-10-18", "follow_up_by_max": "2023-11-30"}
        block = monitor.check_read_arguments(search, leaked)
        self.assertEqual(block["reason"], "missing_crm_status_filter")
        self.assertEqual(block["leaked_fields"], ["follow_up_by_min", "follow_up_by_max"])
        self.assertIn('status="Lead"', block["hint"])
        self.assertIn("copied from analytics", block["hint"])
        block = monitor.check_read_arguments(search, {**leaked, "status": "Lead"})
        self.assertEqual(block["reason"], "cross_domain_date_filter_leakage")
        self.assertIsNone(monitor.check_read_arguments(search, {**query, "status": "Lead"}))
        for specific in ({"customer_name": "Customer"}, {"customer_email": "person@external.com"},
                         {**query, "status": "Qualified"}):
            self.assertIsNone(monitor.check_read_arguments(search, specific))
        self.assertIsNone(monitor.check_read_arguments(search, {
            **query, "status": "Lead", "follow_up_by_min": "2024-01-01",
        }))
        explicit_dates = GenericSideEffectMonitor(
            fact_store=facts, required_crm_target_status="Lead", block_crm_analytics_date_leakage=False,
        )
        self.assertIsNone(explicit_dates.check_read_arguments(search, {**leaked, "status": "Lead"}))
        self.assertEqual(monitor.read_call_count, 0)
        self.assertEqual(monitor.blocked_side_effect_calls, 0)

    def test_run_full_workbench_task_v2_read_guards_isolated_from_other_methods(self):
        from src.tools.state import reset_state

        dates = {"time_min": "2023-10-18", "time_max": "2023-11-30"}
        query = {"assigned_to_email": "nadia.moreau@atlas.com", "status": "Lead"}
        leaked = {"assigned_to_email": "nadia.moreau@atlas.com",
                  "follow_up_by_min": "2023-10-18", "follow_up_by_max": "2023-11-30"}

        def run_script(method, tools, task, calls):
            responses = [({"content": "", "tool_calls": [{"id": str(i), "name": name, "arguments": args}]}, 0)
                         for i, (name, args) in enumerate(calls)]
            responses.append(({"content": "Done.", "tool_calls": []}, 0))
            with (
                patch("src.evals.agent.resolve_route", return_value=object()),
                patch("workbench_full_agents._generate_general_plan", return_value={}),
                patch("workbench_full_agents._call_structured_safe", side_effect=responses),
            ):
                return run_full_workbench_task(
                    method=method, model_name="fake", tools=tools, task=task, datetime_prefix="Runtime date",
                )

        calls = [
            ("analytics_engaged_users_count", dates),
            ("customer_relationship_manager_search_customers", leaked),
            ("customer_relationship_manager_search_customers", {**leaked, "status": "Lead"}),
            ("customer_relationship_manager_search_customers", query),
            ("customer_relationship_manager_search_customers", query),
        ]
        for method in ("improved_2_v2", "improved_1"):
            with self.subTest(method=method):
                reset_state()
                result = run_script(
                    method, resolve_task_tools(["analytics", "crm"]),
                    "Check analytics and delete all leads assigned to nadia.moreau@atlas.com", calls,
                )
                self.assertTrue(result["framework_success"])
                self.assertEqual(result["blocked_side_effect_calls"], 0)
                if method == "improved_2_v2":
                    for position, reason in ((1, "missing_crm_status_filter"),
                                             (2, "cross_domain_date_filter_leakage"),
                                             (4, "redundant_read_without_state_change")):
                        self.assertEqual(json.loads(result["steps"][position]["observation"])["reason"], reason)
                    self.assertEqual(result["read_tool_calls"], 2)
                    self.assertEqual(len(result["function_calls"]), 2)
                else:
                    self.assertEqual(result["read_tool_calls"], 5)
                    self.assertEqual(len(result["function_calls"]), 5)
                    self.assertNotIn('"code": "blocked"', json.dumps(result["steps"]))

        reset_state()
        result = run_script(
            "improved_2_v2", resolve_task_tools(["analytics", "crm"]),
            "Check analytics and find leads with follow-up dates for nadia.moreau@atlas.com",
            [("analytics_engaged_users_count", dates),
             ("customer_relationship_manager_search_customers", {**leaked, "status": "Lead"})],
        )
        self.assertEqual(result["read_tool_calls"], 2)

        # A read that throws remains retryable and still counts as an attempted read.
        reset_state()
        bad_read = ("calendar_search_events", {"time_min": "not a timestamp"})
        result = run_script("improved_2_v2", resolve_task_tools(["calendar"]), "Check calendar events", [bad_read, bad_read])
        self.assertEqual(result["read_tool_calls"], 2)
        self.assertEqual(len(result["function_calls"]), 2)
        self.assertTrue(all(step["observation"].startswith("Error calling calendar.search_events") for step in result["steps"][:2]))


    def test_extract_tool_property_orders_and_schema_order_feedback(self):
        from src.evals.agent import _sanitized_tool_schemas

        schemas, mapping = _sanitized_tool_schemas(resolve_task_tools(["crm"]))
        original_schema = json.dumps(schemas, ensure_ascii=False)
        orders = _extract_tool_property_orders(schemas, mapping)
        search = "customer_relationship_manager.search_customers"
        self.assertLess(orders[search].index("status"), orders[search].index("assigned_to_email"))
        facts = VerifiedFactStore("Find leads for nadia.moreau@atlas.com")
        facts.ingest_read_observation("analytics.engaged_users_count", "{}", arguments={
            "time_min": "2023-10-18", "time_max": "2023-11-30",
        })
        monitor = GenericSideEffectMonitor(
            fact_store=facts, required_crm_target_status="Lead",
            block_crm_analytics_date_leakage=True, tool_property_orders=orders,
        )
        arguments = {"assigned_to_email": "nadia.moreau@atlas.com",
                     "follow_up_by_min": "2023-10-18", "follow_up_by_max": "2023-11-30"}
        original_arguments = dict(arguments)
        block = monitor.check_read_arguments(search, arguments)
        self.assertEqual(block["reason"], "missing_crm_status_filter")
        self.assertEqual(list(block["suggested_arguments"]), ["status", "assigned_to_email"])
        self.assertEqual(block["suggested_arguments"], {"status": "Lead", "assigned_to_email": "nadia.moreau@atlas.com"})
        self.assertIn('put "status" BEFORE "assigned_to_email"', block["hint"])
        self.assertIn(json.dumps(block["suggested_arguments"], ensure_ascii=False), block["hint"])
        self.assertIn('status="Lead"', block["hint"])
        self.assertIn("copied from analytics", block["hint"])
        self.assertEqual(arguments, original_arguments)

        monitor.tool_property_orders[search] = ["assigned_to_email", "status"] + [
            key for key in orders[search] if key not in {"assigned_to_email", "status"}
        ]
        reordered = monitor.check_read_arguments(search, arguments)
        self.assertEqual(list(reordered["suggested_arguments"]), ["assigned_to_email", "status"])
        self.assertNotIn('put "status" BEFORE "assigned_to_email"', reordered["hint"])

        monitor.tool_property_orders[search] = list(orders[search])
        date_leak = monitor.check_read_arguments(search, {
            **arguments, "status": "Lead", "last_contact_date_min": "2024-01-01",
        })
        self.assertEqual(date_leak["reason"], "cross_domain_date_filter_leakage")
        self.assertEqual(list(date_leak["suggested_arguments"]), ["status", "assigned_to_email"])
        self.assertIn(json.dumps(date_leak["suggested_arguments"], ensure_ascii=False), date_leak["hint"])
        self.assertEqual(json.dumps(schemas, ensure_ascii=False), original_schema)
        self.assertEqual(_extract_tool_property_orders([None, {}, {"function": {"name": "bad"}}], {}), {})

    def test_run_full_workbench_task_v2_passes_schema_property_orders_to_read_guard(self):
        from src.evals.agent import _sanitized_tool_schemas
        from src.tools.state import reset_state

        tools = resolve_task_tools(["analytics", "crm"])
        expected_schema, _ = _sanitized_tool_schemas(tools)
        expected_json = json.dumps(expected_schema, ensure_ascii=False)
        dates = {"time_min": "2023-10-18", "time_max": "2023-11-30"}
        missing = {"assigned_to_email": "nadia.moreau@atlas.com",
                   "follow_up_by_min": "2023-10-18", "follow_up_by_max": "2023-11-30"}
        corrected = {"status": "Lead", "assigned_to_email": "nadia.moreau@atlas.com"}
        for method in ("improved_2_v2", "improved_1"):
            with self.subTest(method=method):
                reset_state()
                calls = [("analytics_engaged_users_count", dates),
                         ("customer_relationship_manager_search_customers", missing),
                         ("customer_relationship_manager_search_customers", corrected)]
                observed_schemas = []
                captured = {}

                def fake_llm(route, system_prompt, messages, tools_schema, temperature):
                    observed_schemas.append(json.dumps(tools_schema, ensure_ascii=False))
                    captured["messages"] = json.loads(json.dumps(messages))
                    index = sum(m["role"] == "assistant" for m in messages)
                    if index == len(calls):
                        return {"content": "Done.", "tool_calls": []}, 0
                    name, args = calls[index]
                    return {"content": "", "tool_calls": [{"id": str(index), "name": name, "arguments": args}]}, 0

                with (
                    patch("src.evals.agent.resolve_route", return_value=object()),
                    patch("workbench_full_agents._generate_general_plan", return_value={}),
                    patch("workbench_full_agents._call_structured_safe", side_effect=fake_llm),
                ):
                    result = run_full_workbench_task(
                        method=method, model_name="fake", tools=tools,
                        task="Check analytics and delete all leads assigned to nadia.moreau@atlas.com",
                        datetime_prefix="Runtime date",
                    )
                self.assertTrue(result["framework_success"])
                self.assertEqual(result["blocked_side_effect_calls"], 0)
                self.assertTrue(all(schema == expected_json for schema in observed_schemas))
                self.assertEqual(json.dumps(_sanitized_tool_schemas(tools)[0], ensure_ascii=False), expected_json)
                if method == "improved_2_v2":
                    block = json.loads(result["steps"][1]["observation"])
                    self.assertEqual(list(block["suggested_arguments"]), ["status", "assigned_to_email"])
                    self.assertIn('put "status" BEFORE "assigned_to_email"', block["hint"])
                    self.assertEqual(result["steps"][1]["action_input"], missing)
                    self.assertEqual(result["steps"][2]["action_input"], corrected)
                    self.assertEqual(result["read_tool_calls"], 2)
                    tool_messages = [m for m in captured["messages"] if m["role"] == "tool"]
                    self.assertIn("suggested_arguments", tool_messages[1]["content"])
                else:
                    self.assertEqual(result["read_tool_calls"], 3)
                    self.assertNotIn("suggested_arguments", result["steps"][1]["observation"])

    def test_run_full_workbench_task_v2_crm_pagination_gate_nudges_once_per_capped_page(self):
        from src.tools import customer_relationship_manager as crm
        from src.tools.state import reset_state

        final = {"content": "Done.", "tool_calls": []}

        def response(calls):
            return {"content": "", "tool_calls": [
                {"id": str(i), "name": name, "arguments": args}
                for i, (name, args) in enumerate(calls)
            ]}

        scenarios = (
            ("partial_second_page", "nadia.moreau@atlas.com", "delete", True, False, 1),
            ("two_capped_pages", "raj.patel@atlas.com", "delete", True, False, 2),
            ("ignores_nudge", "nadia.moreau@atlas.com", "delete", False, False, 1),
            ("notes_do_not_advance", "nadia.moreau@atlas.com", "notes", False, False, 0),
            ("assignment_advances", "nadia.moreau@atlas.com", "assigned_to_email", True, False, 1),
            ("reconciled_delete", "nadia.moreau@atlas.com", "delete", True, True, 1),
            ("reconciled_assignment", "nadia.moreau@atlas.com", "assigned_to_email", True, True, 1),
            ("reconciled_notes", "nadia.moreau@atlas.com", "notes", False, True, 0),
        )
        for label, assignee, mutation, finish, recover, expected_nudges in scenarios:
            with self.subTest(label=label):
                reset_state()
                query = {"assigned_to_email": assignee, "status": "Lead"}
                # Gather the scripted pages from an isolated sandbox, then reset it.
                pages = []
                while True:
                    page = json.loads(crm.search_customers(**query))
                    pages.append(page)
                    for row in page:
                        crm.delete_customer(customer_id=row["customer_id"])
                    if len(page) < 5:
                        break
                reset_state()
                script = []
                action = "customer_relationship_manager_" + (
                    "delete_customer" if mutation == "delete" else "update_customer"
                )
                for page_idx, page in enumerate(pages if finish else pages[:1]):
                    script.append(response([("customer_relationship_manager_search_customers", query)]))
                    if page:
                        calls = []
                        for row in page:
                            args = {"customer_id": row["customer_id"]}
                            if mutation != "delete":
                                args.update(field=mutation, new_value=(
                                    "sofia.santos@atlas.com" if mutation == "assigned_to_email" else "Reviewed"
                                ))
                            calls.append((action, args))
                        script.append(response(calls))
                    if recover and page_idx == 0:
                        script.append(response([("reconcile_action_state", {"action_id": "act_005"})]))
                    script.append(final)
                script.append(final)  # A repeated final answer must not cause a loop.
                captured = []

                def fake_llm(route, system_prompt, messages, tools_schema, temperature):
                    captured[:] = json.loads(json.dumps(messages))
                    self.assertTrue(script, "Pagination gate exhausted the scripted responses")
                    return script.pop(0), 0

                injector = MultiToolFaultInjector(
                    failure_phase="after_write", fail_on_call=5,
                    target_tool="customer_relationship_manager." + (
                        "delete_customer" if mutation == "delete" else "update_customer"
                    ),
                ) if recover else None
                with (
                    patch("src.evals.agent.resolve_route", return_value=object()),
                    patch("workbench_full_agents._generate_general_plan", return_value={}),
                    patch("workbench_full_agents._call_structured_safe", side_effect=fake_llm),
                ):
                    result = run_full_workbench_task(
                        method="improved_2_v2", model_name="fake", tools=resolve_task_tools(["crm"]),
                        task=f"Process all leads assigned to {assignee}; updates may assign them to sofia.santos@atlas.com",
                        datetime_prefix="Runtime date", fault_injector=injector,
                    )
                nudges = [s for s in result["steps"] if s["action"] == "crm_pagination_gate_nudge"]
                self.assertEqual(len(nudges), expected_nudges)
                self.assertTrue(result["framework_success"])
                self.assertEqual(result["error"], "")
                self.assertEqual(result["steps"][-1]["action"], "Final Answer")
                for nudge in nudges:
                    ordered = {"status": "Lead", "assigned_to_email": assignee}
                    self.assertIn(json.dumps(ordered), nudge["observation"])
                    self.assertTrue(any(m["role"] == "user" and m["content"] == nudge["observation"] for m in captured))
                if finish:
                    self.assertEqual(json.loads(crm.search_customers(**query)), [])
                    searches = [s for s in result["steps"] if s["action"] == "customer_relationship_manager.search_customers"]
                    self.assertLess(len(json.loads(searches[-1]["observation"])), 5)
                if recover:
                    self.assertEqual(result["reconciliation_calls"], 1)
                    self.assertEqual(result["recovery_results"][0]["status"], "confirmed_present")

    def test_crm_pagination_gate_skips_no_action_and_other_methods(self):
        from src.tools import customer_relationship_manager as crm
        from src.tools.state import reset_state

        cases = (
            ("no_writes", "improved_2_v2", 5, 0, None),
            ("partial_page", "improved_2_v2", 1, 1, None),
            ("partial_mutations", "improved_2_v2", 5, 4, None),
            ("uncertain", "improved_2_v2", 5, 5, "uncertain"),
            ("failed", "improved_2_v2", 5, 5, "failed"),
            ("improved_1", "improved_1", 5, 5, None),
            ("baseline", "baseline", 5, 5, None),
            ("last_iteration", "improved_2_v2", 5, 5, None),
        )
        for label, method, page_size, writes, fault in cases:
            with self.subTest(label=label):
                reset_state()
                query = {"status": "Lead", "assigned_to_email": "nadia.moreau@atlas.com"}
                page = json.loads(crm.search_customers(**query))
                if page_size == 1:
                    query["customer_name"] = page[0]["customer_name"]
                script = [({"content": "", "tool_calls": [{"id": "search", "name": "customer_relationship_manager_search_customers", "arguments": query}]}, 0)]
                if writes:
                    script.append(({"content": "", "tool_calls": [
                        {"id": str(i), "name": "customer_relationship_manager_delete_customer", "arguments": {"customer_id": row["customer_id"]}}
                        for i, row in enumerate(page[:writes])
                    ]}, 0))
                injector = None
                if fault:
                    injector = MultiToolFaultInjector(failure_phase="after_write", target_tool="email.send_email")
                    script.append(({"content": "", "tool_calls": [{"id": "send", "name": "email_send_email", "arguments": {
                        "recipient": "nadia.moreau@atlas.com", "subject": "Update", "body": "Processed records",
                    }}]}, 0))
                    if fault == "failed":
                        script.append(({"content": "", "tool_calls": [{"id": "reconcile", "name": "reconcile_action_state", "arguments": {"action_id": "act_006"}}]}, 0))
                script.append(({"content": "Done.", "tool_calls": []}, 0))
                with (
                    patch("src.evals.agent.resolve_route", return_value=object()),
                    patch("workbench_full_agents._generate_general_plan", return_value={}),
                    patch("workbench_full_agents._call_structured_safe", side_effect=script) as llm,
                    patch.object(GenericStateReconciler, "reconcile_action_state", return_value={"status": "unexpected_present"}),
                ):
                    result = run_full_workbench_task(
                        method=method, model_name="fake", tools=resolve_task_tools(["crm", "email"]),
                        task="Process all leads assigned to nadia.moreau@atlas.com", datetime_prefix="Runtime date",
                        max_iterations=3 if label == "last_iteration" else 15, fault_injector=injector,
                    )
                self.assertNotIn("crm_pagination_gate_nudge", [s["action"] for s in result["steps"]])
                self.assertEqual(result["steps"][-1]["action"], "Final Answer")
                self.assertEqual(llm.call_count, len(script))
                if fault:
                    self.assertFalse(result["framework_success"])
                    self.assertEqual(result["has_uncertain_actions"], fault == "uncertain")
                    self.assertEqual(result["has_failed_actions"], fault == "failed")
                else:
                    self.assertTrue(result["framework_success"])


    def test_truncate_observation_for_llm_preserves_full_list_summary_and_plain_text_bounds(self):
        short = '[{"status": "Lead"}]'
        self.assertEqual(_truncate_observation_for_llm(short, len(short)), short)
        self.assertEqual(_truncate_observation_for_llm(short, 0), short)
        records = [
            {"task_id": f"{i:08d}", "task_name": f"Task {i}",
             "assigned_to_email": ["a@atlas.com", "b@atlas.com", "c@atlas.com"][i % 3],
             "board": "Front end" if i % 2 else "Back end", "notes": "detail " * 80,
             "missing": float("nan")}
            for i in range(150)
        ]
        raw = json.dumps(records, ensure_ascii=False)
        bounded = _truncate_observation_for_llm(raw, 2000)
        self.assertLessEqual(len(bounded), 2200)
        self.assertIn("[Full-List Summary across all 150 returned items]", bounded)
        for email in ("a@atlas.com", "b@atlas.com", "c@atlas.com"):
            self.assertIn(f"{email}=50", bounded)
        self.assertIn("Back end=75, Front end=75", bounded)
        summary = bounded.split("[Full-List Summary", 1)[1]
        self.assertNotIn("notes:", summary)
        self.assertNotIn("task_id:", summary)
        self.assertNotIn("missing:", summary)
        self.assertEqual(_truncate_observation_for_llm(raw, 2000), bounded)
        # A single record larger than the cap must not bypass the limit.
        huge = json.dumps([{**records[0], "notes": "x" * 20000}])
        single = _truncate_observation_for_llm(huge, 2000)
        self.assertLessEqual(len(single), 2200)
        self.assertIn("[Full-List Summary across all 1 returned items]", single)
        plain = _truncate_observation_for_llm("x" * 3000, 1000)
        self.assertTrue(plain.startswith("x" * 1000))
        self.assertIn("truncated 2000 chars", plain)

    def test_compact_messages_for_context_budget_compacts_only_older_tool_turns(self):
        records = [{"assigned_to_email": "a@atlas.com", "board": "Front end", "notes": "x" * 300} for _ in range(20)]
        content = json.dumps(records)
        messages = [{"role": "user", "content": "The complete original task"}]
        for i in range(5):
            messages.extend([
                {"role": "assistant", "content": f"Turn {i}", "tool_calls": [
                    {"id": str(i), "function": {"name": "search", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": str(i), "content": content},
            ])
        original = json.loads(json.dumps(messages))
        self.assertIs(_compact_messages_for_context_budget("prompt", [], messages, max_context_chars=100000), messages)
        self.assertIs(_compact_messages_for_context_budget("prompt", [], messages, max_context_chars=0), messages)
        compacted = _compact_messages_for_context_budget("prompt", [], messages, max_context_chars=20000)
        self.assertEqual(messages, original)
        self.assertIsNot(compacted, messages)
        self.assertEqual(compacted[0], messages[0])
        self.assertEqual(compacted[-4:], messages[-4:])
        self.assertLessEqual(8 + sum(_estimate_message_chars(m) for m in compacted), 20000)
        self.assertIn("[Full-List Summary across all 20 returned items]", compacted[2]["content"])
        self.assertIn("a@atlas.com=20", compacted[2]["content"])
        for index, message in enumerate(messages):
            if message["role"] != "tool":
                self.assertEqual(compacted[index], message)
        for turns in (1, 2):
            recent = messages[:1 + turns * 2]
            self.assertEqual(_compact_messages_for_context_budget("prompt", [], recent, max_context_chars=1), recent)
        bounded = _truncate_observation_for_llm(content, 2000)
        older = _compact_earlier_tool_content(bounded)
        self.assertIn("Compacted earlier tool output: 20 items", older)
        self.assertIn("across all 20 returned items", older)
        feedback = "\n[Schedule Summary for date] Busy: 10-11\n[CRM Result Summary] Returned 5"
        self.assertIn("[Schedule Summary", _compact_earlier_tool_content(content + feedback))
        self.assertIn("[CRM Result Summary", _compact_earlier_tool_content(content + feedback))

    def test_run_full_workbench_task_v2_context_budget_preserves_fact_store_and_isolates_methods(self):
        from src.evals.agent import _sanitized_tool_schemas
        from src.tools import project_management
        from src.tools.state import reset_state

        tools = resolve_task_tools(["project_management", "email"])
        schemas, _ = _sanitized_tool_schemas(tools)
        records = [{"task_id": f"{i:08d}", "assigned_to_email": "a@atlas.com", "board": "Front end", "notes": "x" * 300} for i in range(150)]
        records[-1]["notes"] += " Contact tail.observed@atlas.com"
        raw = json.dumps(records)
        prompts = {}
        for method in ("baseline", "improved_1", "improved_2_v2", "improved_3"):
            with self.subTest(method=method):
                reset_state()
                captured = []
                calls = [("project_management_search_tasks", {"board": board}) for board in ("Front end", "Back end", "Design", "Other")]
                calls.append(("email_send_email", {"recipient": "tail.observed@atlas.com", "subject": "Update", "body": "Done"}))

                def fake_llm(route, system_prompt, messages, tools_schema, temperature):
                    captured.append((system_prompt, json.loads(json.dumps(messages)), json.loads(json.dumps(tools_schema))))
                    index = len(captured) - 1
                    if index == len(calls):
                        return {"content": "Done.", "tool_calls": []}, 0
                    name, arguments = calls[index]
                    return {"content": "", "tool_calls": [{"id": str(index), "name": name, "arguments": arguments}]}, 0

                with (
                    patch("src.evals.agent.resolve_route", return_value=object()),
                    patch("workbench_full_agents._generate_general_plan", return_value={}),
                    patch("workbench_full_agents._generate_dynamic_subgoal_plan", return_value={}),
                    patch.object(project_management.search_tasks, "func", return_value=raw),
                    patch("workbench_full_agents._call_structured_safe", side_effect=fake_llm),
                ):
                    result = run_full_workbench_task(
                        method=method, model_name="fake", tools=tools, task="Inspect tasks and send an update",
                        datetime_prefix="Runtime date", max_observation_chars=2000, max_context_chars=20000,
                    )
                self.assertTrue(result["framework_success"], result["error"])
                self.assertEqual(result["blocked_side_effect_calls"], 0)
                self.assertEqual(len(result["mutating_function_calls"]), 1)
                self.assertTrue(all(step["observation"] == raw for step in result["steps"][:4]))
                self.assertTrue(all(seen[2] == schemas for seen in captured))
                prompts[method] = captured[0][0]
                tool_contents = [m["content"] for m in captured[-1][1] if m["role"] == "tool"]
                if method == "improved_2_v2":
                    self.assertTrue(any("[Compacted earlier tool output" in c for c in tool_contents))
                    self.assertTrue(any("[truncated:" in c for c in tool_contents))
                    self.assertNotIn("tail.observed@atlas.com", tool_contents[0])
                    for prompt, messages, tool_schema in captured:
                        total = len(prompt) + len(json.dumps(tool_schema, ensure_ascii=False)) + sum(_estimate_message_chars(m) for m in messages)
                        self.assertLessEqual(total, 20000)
                else:
                    self.assertTrue(all(c.startswith(raw) for c in tool_contents[:4]))
                    self.assertTrue(all("[Compacted earlier tool output" not in c for c in tool_contents))
        self.assertIn("Planner-Guided ReAct", prompts["improved_2_v2"])
        self.assertNotIn("Full-List Summary", prompts["improved_2_v2"])


if __name__ == "__main__":
    unittest.main()
