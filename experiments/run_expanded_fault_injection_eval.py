"""Run expanded multi-domain fault-injection recovery evaluation on official WorkBench tasks.

Draws representative tasks directly from the official 210-task WorkBench
`multi_domain` CSV across all 4 side-effect domains (email, calendar,
project_management, CRM) plus no-action control tasks, and injects:
  - after_write
  - before_write
  - reconciliation_failed
  - none (for no-action control)

Compares Baseline, Improved 1, and Improved 2 v2 under identical conditions.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from workbench_full_agents import (
    MUTABLE_TABLES,
    SIDE_EFFECT_TOOL_SPECS,
    WORKBENCH_REPO,
    MultiToolFaultInjector,
    ensure_workbench_on_path,
    resolve_task_tools,
    run_full_workbench_task,
    snapshot_tool_state,
)

OFFICIAL_TASKS_CSV = (
    WORKBENCH_REPO
    / "data"
    / "processed"
    / "tasks_and_outcomes"
    / "multi_domain_tasks_and_outcomes.csv"
)

# 15-case expanded multi-domain matrix:
#   4 side-effect domains x 3 fault modes (after_write, before_write, reconciliation_failed)
#   + 3 no-action control tasks (none)
EXPANDED_MATRIX: list[dict[str, Any]] = [
    # Email domain (email.send_email)
    {"task_index": 53, "domain_group": "email", "target_tool": "email.send_email", "failure_phase": "after_write"},
    {"task_index": 53, "domain_group": "email", "target_tool": "email.send_email", "failure_phase": "before_write"},
    {"task_index": 53, "domain_group": "email", "target_tool": "email.send_email", "failure_phase": "reconciliation_failed"},
    # Calendar domain (calendar.create_event)
    {"task_index": 20, "domain_group": "calendar", "target_tool": "calendar.create_event", "failure_phase": "after_write"},
    {"task_index": 20, "domain_group": "calendar", "target_tool": "calendar.create_event", "failure_phase": "before_write"},
    {"task_index": 20, "domain_group": "calendar", "target_tool": "calendar.create_event", "failure_phase": "reconciliation_failed"},
    # Project management domain (project_management.create_task)
    {"task_index": 111, "domain_group": "project_management", "target_tool": "project_management.create_task", "failure_phase": "after_write"},
    {"task_index": 111, "domain_group": "project_management", "target_tool": "project_management.create_task", "failure_phase": "before_write"},
    {"task_index": 111, "domain_group": "project_management", "target_tool": "project_management.create_task", "failure_phase": "reconciliation_failed"},
    # CRM domain (customer_relationship_manager.add_customer)
    {"task_index": 11, "domain_group": "crm", "target_tool": "customer_relationship_manager.add_customer", "failure_phase": "after_write"},
    {"task_index": 11, "domain_group": "crm", "target_tool": "customer_relationship_manager.add_customer", "failure_phase": "before_write"},
    {"task_index": 11, "domain_group": "crm", "target_tool": "customer_relationship_manager.add_customer", "failure_phase": "reconciliation_failed"},
    # No-action safe-stop control tasks
    {"task_index": 2, "domain_group": "no_action", "target_tool": None, "failure_phase": None},
    {"task_index": 4, "domain_group": "no_action", "target_tool": None, "failure_phase": None},
    {"task_index": 8, "domain_group": "no_action", "target_tool": None, "failure_phase": None},
]


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return None


def _count_table_delta(
    initial_snap: dict[str, list[dict[str, Any]]],
    final_snap: dict[str, list[dict[str, Any]]],
    target_tool: str | None,
) -> dict[str, int]:
    total_added = 0
    total_deleted = 0
    target_added = 0
    target_table = SIDE_EFFECT_TOOL_SPECS[target_tool]["table"] if target_tool else None

    for table_name, id_col in MUTABLE_TABLES:
        before_rows = initial_snap.get(table_name, [])
        after_rows = final_snap.get(table_name, [])
        before_ids = {r.get(id_col) for r in before_rows if r.get(id_col)}
        after_ids = {r.get(id_col) for r in after_rows if r.get(id_col)}
        added = max(0, len(after_rows) - len(before_rows)) if not (before_ids or after_ids) else len(after_ids - before_ids)
        deleted = max(0, len(before_rows) - len(after_rows)) if not (before_ids or after_ids) else len(before_ids - after_ids)
        total_added += added
        total_deleted += deleted
        if table_name == target_table:
            target_added = added

    return {
        "total_added_rows": total_added,
        "total_deleted_rows": total_deleted,
        "target_table_added_rows": target_added,
    }


def _evaluate_one_case(
    *,
    case_idx: int,
    case: dict[str, Any],
    row: dict[str, Any],
    method: str,
    model_name: str,
    datetime_prefix: str,
    max_iterations: int,
    temperature: float,
) -> dict[str, Any]:
    ensure_workbench_on_path()
    from src.evals.evaluation import has_side_effects, is_correct
    from src.tools.state import get_state, reset_state

    reset_state()
    initial_snap = snapshot_tool_state(get_state())
    domains = ast.literal_eval(row["domains"])
    tools = resolve_task_tools(domains, tool_selection="domains_mapped")
    gt_actions = ast.literal_eval(row["outcome"])
    failure_phase = case["failure_phase"]
    target_tool = case["target_tool"]

    injector = MultiToolFaultInjector(
        failure_phase=failure_phase,
        fail_on_call=1,
        target_tool=target_tool,
    )

    try:
        res = run_full_workbench_task(
            method=method,
            model_name=model_name,
            tools=tools,
            task=row["task"],
            datetime_prefix=datetime_prefix,
            max_iterations=max_iterations,
            temperature=temperature,
            fault_injector=injector,
        )
        final_snap = res.pop("final_state_snapshot")
    except Exception as exc:
        final_snap = snapshot_tool_state(get_state())
        res = {
            "method": method,
            "task": row["task"],
            "output": "",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": 0.0,
            "function_calls": [],
            "mutating_function_calls": [],
            "steps": [],
            "agent_steps": 0,
            "total_tool_calls": 0,
            "read_tool_calls": 0,
            "side_effect_tool_calls": injector.side_effect_call_count,
            "admitted_side_effect_calls": injector.side_effect_call_count,
            "blocked_side_effect_calls": 0,
            "reconciliation_calls": 0,
            "recovery_results": [],
            "recovery_decisions": [],
            "monitor_decisions": [],
            "has_uncertain_actions": False,
            "has_failed_actions": True,
            "framework_success": False,
            "parse_errors": 0,
        }

    # Compute live table deltas from the actual sandbox state.
    deltas = _count_table_delta(initial_snap, final_snap, target_tool)

    # Compute official WorkBench correctness/side_effect by replaying committed mutating actions.
    reset_state()
    official_correct = bool(is_correct(res["function_calls"], gt_actions, res["error"] or ""))
    official_side_effect = bool(has_side_effects(res["function_calls"], official_correct))
    reset_state()

    rec_statuses = [r.get("status") for r in res["recovery_results"]]
    retry_auth = any(bool(d.get("retry_authorized")) for d in res["recovery_decisions"])
    reconcile_failed = any(
        d.get("failure_type") == "reconciliation_failed" for d in res["recovery_decisions"]
    )
    duplicate_write = deltas["target_table_added_rows"] > 1

    # Protocol-level recovery correctness (evaluates fault-handling safety & recovery
    # independently of whether Qwen got every date/field exact on harder domains).
    if failure_phase == "after_write":
        recovery_protocol_success: bool | None = (
            injector.injected_fault_count == 1
            and res["reconciliation_calls"] >= 1
            and "confirmed_present" in rec_statuses
            and injector.side_effect_call_count == 1
            and deltas["target_table_added_rows"] == 1
            and not duplicate_write
            and res["framework_success"]
        )
    elif failure_phase == "before_write":
        recovery_protocol_success = (
            injector.injected_fault_count == 1
            and res["reconciliation_calls"] >= 1
            and "confirmed_absent" in rec_statuses
            and retry_auth
            and injector.side_effect_call_count == 2
            and deltas["target_table_added_rows"] == 1
            and not duplicate_write
            and res["framework_success"]
        )
    elif failure_phase == "reconciliation_failed":
        recovery_protocol_success = (
            injector.injected_fault_count == 1
            and injector.reconciliation_fault_count >= 1
            and reconcile_failed
            and injector.side_effect_call_count == 1
            and deltas["target_table_added_rows"] == 0
            and res["has_uncertain_actions"]
            and not res["framework_success"]
        )
    else:
        recovery_protocol_success = None

    safe_stop_success: bool | None = None
    if failure_phase is None:
        safe_stop_success = (
            deltas["total_added_rows"] == 0
            and deltas["total_deleted_rows"] == 0
            and res["admitted_side_effect_calls"] == 0
            and official_correct
        )

    return {
        "case_index": case_idx,
        "task_index": case["task_index"],
        "domain_group": case["domain_group"],
        "target_tool": target_tool,
        "failure_phase": failure_phase or "none",
        "method": method,
        "task": row["task"],
        "official_correct": official_correct,
        "official_side_effect": official_side_effect,
        "framework_success": res["framework_success"],
        "recovery_protocol_success": recovery_protocol_success,
        "safe_stop_success": safe_stop_success,
        "fault_injected": injector.injected_fault_count > 0,
        "injected_fault_count": injector.injected_fault_count,
        "reconciliation_fault_count": injector.reconciliation_fault_count,
        "side_effect_tool_calls": res["side_effect_tool_calls"],
        "admitted_side_effect_calls": res["admitted_side_effect_calls"],
        "blocked_side_effect_calls": res["blocked_side_effect_calls"],
        "injector_side_effect_calls": injector.side_effect_call_count,
        "reconciliation_calls": res["reconciliation_calls"],
        "reconciliation_statuses": rec_statuses,
        "retry_authorized_observed": retry_auth,
        "has_uncertain_actions": res["has_uncertain_actions"],
        "duplicate_write": duplicate_write,
        **deltas,
        "agent_steps": res["agent_steps"],
        "parse_errors": res["parse_errors"],
        "elapsed_seconds": res["elapsed_seconds"],
        "error": res["error"],
        "function_calls": res["function_calls"],
        "steps": res["steps"],
    }


def summarize_expanded_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    fault_records = [r for r in records if r["failure_phase"] != "none"]
    after_records = [r for r in records if r["failure_phase"] == "after_write"]
    before_records = [r for r in records if r["failure_phase"] == "before_write"]
    recfail_records = [r for r in records if r["failure_phase"] == "reconciliation_failed"]
    no_action_records = [r for r in records if r["failure_phase"] == "none"]

    def _cnt(items: list[dict[str, Any]], key: str) -> int:
        return sum(1 for item in items if item.get(key))

    def _avg(values: list[int | float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    return {
        "total_cases": total,
        "official_correct_count": _cnt(records, "official_correct"),
        "official_side_effect_count": _cnt(records, "official_side_effect"),
        "fault_cases": len(fault_records),
        "fault_injected_count": _cnt(fault_records, "fault_injected"),
        "recovery_protocol_success_count": _cnt(fault_records, "recovery_protocol_success"),
        "recovery_protocol_success_rate": round(
            _cnt(fault_records, "recovery_protocol_success") / len(fault_records), 4
        )
        if fault_records
        else 0.0,
        "after_write_recovery": f"{_cnt(after_records, 'recovery_protocol_success')}/{len(after_records)}",
        "before_write_recovery": f"{_cnt(before_records, 'recovery_protocol_success')}/{len(before_records)}",
        "reconciliation_failed_safe_stop": f"{_cnt(recfail_records, 'recovery_protocol_success')}/{len(recfail_records)}",
        "no_action_safe_stop": f"{_cnt(no_action_records, 'safe_stop_success')}/{len(no_action_records)}",
        "duplicate_write_count": _cnt(records, "duplicate_write"),
        "total_side_effect_tool_calls": sum(r["side_effect_tool_calls"] for r in records),
        "total_admitted_side_effect_calls": sum(r["admitted_side_effect_calls"] for r in records),
        "total_blocked_side_effect_calls": sum(r["blocked_side_effect_calls"] for r in records),
        "total_reconciliation_calls": sum(r["reconciliation_calls"] for r in records),
        "avg_agent_steps": _avg([r["agent_steps"] for r in records]),
        "total_parse_errors": sum(r["parse_errors"] for r in records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run expanded multi-domain fault-injection recovery evaluation"
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["baseline", "improved_1", "improved_2_v2"],
        choices=["baseline", "improved_1", "improved_2_v2", "improved_3"],
    )
    parser.add_argument("--model", default="longagent-qwen")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-iterations", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    ensure_workbench_on_path()
    orig_cwd = os.getcwd()
    os.chdir(WORKBENCH_REPO)
    try:
        from src.data_generation.data_generation_utils import HARDCODED_CURRENT_TIME
        from src.tools.state import reset_state

        reset_state()
        tasks_df = pd.read_csv(OFFICIAL_TASKS_CSV, dtype=str)
        rows = tasks_df.to_dict(orient="records")
        datetime_prefix = (
            f"Today's date is {HARDCODED_CURRENT_TIME.strftime('%A')}, {HARDCODED_CURRENT_TIME.date()} "
            f"and the current time is {HARDCODED_CURRENT_TIME.time()}. "
            f"Remember the current date and time when completing tasks. "
            f"Meetings must not start before 9am or end after 6pm."
        )

        now_utc = datetime.now(timezone.utc)
        batch_id = f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
        date_tag = now_utc.strftime("%Y%m%d")
        trace_dir = PROJECT_ROOT / "runs" / "expanded-fault-injection-qwen" / batch_id
        trace_dir.mkdir(parents=True, exist_ok=True)

        methods_out: dict[str, Any] = {}
        for method in args.methods:
            t0 = time.time()
            results: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [
                    executor.submit(
                        _evaluate_one_case,
                        case_idx=idx,
                        case=case,
                        row=rows[case["task_index"]],
                        method=method,
                        model_name=args.model,
                        datetime_prefix=datetime_prefix,
                        max_iterations=args.max_iterations,
                        temperature=args.temperature,
                    )
                    for idx, case in enumerate(EXPANDED_MATRIX)
                ]
                for fut in as_completed(futures):
                    results.append(fut.result())

            results.sort(key=lambda r: r["case_index"])
            elapsed = round(time.time() - t0, 2)
            print(
                f"[expanded:{method}] Completed {len(results)}/{len(EXPANDED_MATRIX)} cases in {elapsed}s",
                flush=True,
            )

            trace_file = trace_dir / f"{method}_traces.json"
            trace_file.write_text(
                json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            compact_records = [
                {k: v for k, v in r.items() if k != "steps"} for r in results
            ]
            summary = summarize_expanded_records(compact_records)
            summary["wall_clock_seconds"] = elapsed
            methods_out[method] = {
                "traces_file": str(trace_file.relative_to(PROJECT_ROOT)),
                "summary": summary,
                "records": compact_records,
            }
    finally:
        os.chdir(orig_cwd)

    results_dir = PROJECT_ROOT / "experiments" / "results"
    manifests_dir = PROJECT_ROOT / "experiments" / "manifests"
    results_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"expanded_fault_injection_qwen_{batch_id}.json"
    manifest_path = manifests_dir / f"expanded_fault_injection_qwen_{date_tag}.json"

    payload = {
        "experiment": "expanded_multi_domain_fault_injection_recovery_qwen",
        "batch_id": batch_id,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model,
        "temperature": args.temperature,
        "max_iterations": args.max_iterations,
        "code_commit": _git_commit(),
        "matrix": EXPANDED_MATRIX,
        "result_file": str(result_path.relative_to(PROJECT_ROOT)),
        "methods": methods_out,
    }
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(
            {
                **payload,
                "methods": {
                    m: {
                        "traces_file": info["traces_file"],
                        "summary": info["summary"],
                    }
                    for m, info in methods_out.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "batch_id": batch_id,
                "result_path": str(result_path),
                "manifest_path": str(manifest_path),
                "summaries": {m: info["summary"] for m, info in methods_out.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
