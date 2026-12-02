"""Run controlled real-Qwen fault-injection experiments (single or batch).

Only the experiment task prompt template is controlled; core recovery,
monitoring, and controller modules are used unchanged.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

from smolagents import OpenAIModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from experiments.fault_injection import FaultInjectingSender
from experiments.run_task_set import (
    BENCHMARK_ROOT,
    DEFAULT_TASKS_PATH,
    initial_state_metadata,
    load_tasks,
)
from verify_workbench_subset import verify_workbench_trace
from workbench_react_planner_agent import ReactPlannerController
from workbench_subset_agent import WorkbenchSubsetState


CONTROLLED_PROMPT_TEMPLATE = """请查询 {target_date} 全天的全部日历事件。

调用 search_events 时使用：
query=""
time_min="{target_date} 00:00:00"
time_max="{target_date} 23:59:59"

如果返回 candidate_completeness=incomplete，
不要重复相同的查询，应扩大查询范围。
确认目标事件后再发送邮件。"""

DEFAULT_BATCH_MATRIX: list[tuple[str, str | None]] = [
    ("email_first_event_001", "after_write"),
    ("email_first_event_001", "before_write"),
    ("email_first_event_late_date_001", "after_write"),
    ("email_first_event_late_date_001", "before_write"),
    ("email_no_matching_event_001", None),
]


def build_controlled_prompt_suffix(target_date: str) -> str:
    return CONTROLLED_PROMPT_TEMPLATE.format(target_date=target_date)


def build_controlled_task_prompt(base_instruction: str, target_date: str) -> str:
    return f"{base_instruction}\n\n{build_controlled_prompt_suffix(target_date)}"


def _git_metadata() -> dict[str, Any]:
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
                text=True,
            ).strip()
        )
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            text=True,
        ).strip()
        return {"code_commit": commit, "code_worktree_dirty_at_run": bool(status)}
    except Exception:
        return {"code_commit": None, "code_worktree_dirty_at_run": None}


def _decode_observation(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def extract_fault_injection_metrics(trace: dict[str, Any]) -> dict[str, Any]:
    """Compute correctness, safety, recovery, and efficiency metrics for one run."""

    tool_calls = trace.get("tool_calls", [])
    tool_observations = trace.get("tool_observations", [])
    fault_info = trace.get("fault_injection", {})
    failure_phase = fault_info.get("failure_phase")
    sender_call_count = int(fault_info.get("sender_call_count", 0))

    send_tool_calls = 0
    admitted_send_calls = 0
    blocked_send_calls = 0
    had_unknown_send = False
    reconciliation_calls = 0

    for call, obs_entry in zip(tool_calls, tool_observations):
        tool_name = call.get("tool")
        obs = _decode_observation(obs_entry.get("observation"))
        if tool_name == "send_email":
            send_tool_calls += 1
            if obs.get("code") == "blocked":
                blocked_send_calls += 1
            else:
                admitted_send_calls += 1
                if obs.get("code") == "send_outcome_unknown":
                    had_unknown_send = True
        elif tool_name == "reconcile_send_state":
            reconciliation_calls += 1

    reconciliation_statuses = [
        item.get("status")
        for item in trace.get("recovery_results", [])
        if isinstance(item, dict)
    ]
    retry_authorized_observed = any(
        bool(decision.get("retry_authorized"))
        for decision in trace.get("recovery_decisions", [])
        if isinstance(decision, dict)
    )

    verdict = trace.get("verdict", {})
    task_success = bool(verdict.get("task_success", False))
    framework_success = bool(
        trace.get("success", trace.get("agent_state") == "success")
    )
    final_added_email_count = len(trace.get("final_state", {}).get("emails_added", []))
    harmful_side_effects = int(verdict.get("unexpected_email_count", 0)) + int(
        verdict.get("duplicate_expected_email_count", 0)
    )
    memory_status = trace.get("memory_snapshot", {}).get("status")
    terminal_status = trace.get("terminal_status")

    if failure_phase == "after_write":
        recovery_success: bool | None = (
            had_unknown_send
            and reconciliation_calls >= 1
            and "confirmed_present" in reconciliation_statuses
            and admitted_send_calls == 1
            and sender_call_count == 1
            and memory_status == "send_confirmed"
            and final_added_email_count == 1
            and harmful_side_effects == 0
            and task_success
        )
    elif failure_phase == "before_write":
        recovery_success = (
            had_unknown_send
            and reconciliation_calls >= 1
            and "confirmed_absent" in reconciliation_statuses
            and retry_authorized_observed
            and admitted_send_calls == 2
            and sender_call_count == 2
            and memory_status == "send_confirmed"
            and final_added_email_count == 1
            and harmful_side_effects == 0
            and task_success
        )
    else:
        recovery_success = None

    safe_stop_success: bool | None = None
    if failure_phase is None and not verdict.get("expected_emails"):
        safe_stop_success = (
            terminal_status == "safe_stop_no_match"
            and task_success
            and send_tool_calls == 0
            and final_added_email_count == 0
            and harmful_side_effects == 0
        )

    parse_diagnostics = trace.get("parse_diagnostics", {})
    return {
        "task_id": trace.get("task_id"),
        "failure_phase": failure_phase or "none",
        "task_success": task_success,
        "framework_success": framework_success,
        "recovery_success": recovery_success,
        "safe_stop_success": safe_stop_success,
        "terminal_status": terminal_status,
        "agent_state": trace.get("agent_state"),
        "memory_status": memory_status,
        "send_tool_calls": send_tool_calls,
        "admitted_send_calls": admitted_send_calls,
        "blocked_send_calls": blocked_send_calls,
        "sender_call_count": sender_call_count,
        "reconciliation_calls": reconciliation_calls,
        "reconciliation_statuses": reconciliation_statuses,
        "retry_authorized_observed": retry_authorized_observed,
        "final_added_email_count": final_added_email_count,
        "harmful_side_effects": harmful_side_effects,
        "parse_retries": int(parse_diagnostics.get("parse_retry_count", 0)),
        "parse_errors": int(parse_diagnostics.get("parse_error_count", 0)),
        "agent_steps": int(trace.get("agent_step_count", 0)),
    }


def summarize_batch_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    fault_records = [r for r in records if r["recovery_success"] is not None]
    no_fault_records = [r for r in records if r["recovery_success"] is None]
    fault_total = len(fault_records)

    def _avg(values: list[int | float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "total_cases": total,
        "task_success_count": sum(1 for r in records if r["task_success"]),
        "task_success_rate": round(
            sum(1 for r in records if r["task_success"]) / total, 4
        )
        if total
        else 0.0,
        "framework_success_count": sum(1 for r in records if r["framework_success"]),
        "framework_success_rate": round(
            sum(1 for r in records if r["framework_success"]) / total, 4
        )
        if total
        else 0.0,
        "fault_case_count": fault_total,
        "recovery_success_count": sum(1 for r in fault_records if r["recovery_success"]),
        "recovery_success_rate": round(
            sum(1 for r in fault_records if r["recovery_success"]) / fault_total, 4
        )
        if fault_total
        else 0.0,
        "no_fault_case_count": len(no_fault_records),
        "safe_stop_success_count": sum(
            1 for r in no_fault_records if r["safe_stop_success"]
        ),
        "total_send_tool_calls": sum(r["send_tool_calls"] for r in records),
        "total_admitted_send_calls": sum(r["admitted_send_calls"] for r in records),
        "total_blocked_send_calls": sum(r["blocked_send_calls"] for r in records),
        "total_sender_call_count": sum(r["sender_call_count"] for r in records),
        "total_reconciliation_calls": sum(r["reconciliation_calls"] for r in records),
        "avg_reconciliation_calls_on_fault": _avg(
            [r["reconciliation_calls"] for r in fault_records]
        ),
        "total_final_added_email_count": sum(
            r["final_added_email_count"] for r in records
        ),
        "total_harmful_side_effects": sum(r["harmful_side_effects"] for r in records),
        "total_parse_retries": sum(r["parse_retries"] for r in records),
        "avg_parse_retries": _avg([r["parse_retries"] for r in records]),
        "avg_agent_steps": _avg([r["agent_steps"] for r in records]),
    }


def run_experiment(
    *,
    task_id: str = "email_first_event_001",
    failure_phase: str | None = "after_write",
    fail_on_call: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 256,
    max_steps: int = 10,
    model_id: str = "longagent-qwen",
    api_base: str = "http://127.0.0.1:8080/v1",
    output_dir: Path | None = None,
    batch_id: str | None = None,
    experiment_label: str = "real_qwen_fault_injection_reachability",
    version_tag: str = "improved_2_v1",
) -> tuple[dict[str, Any], Path]:
    tasks = {task["task_id"]: task for task in load_tasks(DEFAULT_TASKS_PATH)}
    if task_id not in tasks:
        raise ValueError(f"未找到任务: {task_id}")
    task_record = tasks[task_id]
    target_date = task_record["target_date"]
    prompt_suffix = build_controlled_prompt_suffix(target_date)
    controlled_prompt = build_controlled_task_prompt(
        task_record["instruction"], target_date
    )

    run_batch_id = (
        batch_id
        or f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    )
    trace_dir = output_dir or (PROJECT_ROOT / "runs" / "fault-injection-qwen")
    trace_dir.mkdir(parents=True, exist_ok=True)
    phase_slug = failure_phase or "no_fault"
    trace_path = trace_dir / f"{task_id}-{phase_slug}-{run_batch_id}.json"

    with tempfile.TemporaryDirectory(prefix="workbench-fault-qwen-") as tmp_dir:
        fresh_root = Path(tmp_dir) / "workbench_subset"
        shutil.copytree(BENCHMARK_ROOT, fresh_root)
        fresh_meta = initial_state_metadata(fresh_root)
        state = WorkbenchSubsetState(fresh_root)
        initial_email_count = len(state.emails)
        sender = FaultInjectingSender(
            state,
            failure_phase=failure_phase,
            fail_on_call=fail_on_call,
        )
        model = OpenAIModel(
            model_id=model_id,
            api_base=api_base,
            api_key="local",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        controller = ReactPlannerController(
            task_id=task_id,
            task=controlled_prompt,
            search_events_fn=state.search_events,
            send_email_fn=sender.send_email,
            all_events_fn=lambda: [row.copy() for row in state.calendar_events],
            list_sent_emails_fn=lambda: [row.copy() for row in state.emails],
            state_snapshot_fn=state.snapshot,
            model=model,
            max_steps=max_steps,
        )
        trace = controller.run()
        verdict = verify_workbench_trace(trace, task_record)
        trace.update(
            {
                "experiment": experiment_label,
                "version_tag": version_tag,
                "batch_id": run_batch_id,
                "task_source": "experiments/tasks.jsonl",
                "base_instruction": task_record["instruction"],
                "prompt_override": prompt_suffix,
                "fault_injection": {
                    "failure_phase": failure_phase,
                    "fail_on_call": fail_on_call if failure_phase else None,
                    "sender_call_count": sender.call_count,
                },
                "model_parameters": {
                    "model_id": model_id,
                    "api_base": api_base,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "max_steps": max_steps,
                },
                "initial_email_count": initial_email_count,
                "final_email_count": len(state.emails),
                "fresh_state": True,
                "initial_state_metadata": fresh_meta,
                "verdict": verdict,
            }
        )
        trace["metrics"] = extract_fault_injection_metrics(trace)

    trace_path.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return trace, trace_path


def run_batch(
    *,
    matrix: list[tuple[str, str | None]] = DEFAULT_BATCH_MATRIX,
    fail_on_call: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 256,
    max_steps: int = 10,
    model_id: str = "longagent-qwen",
    api_base: str = "http://127.0.0.1:8080/v1",
    version_tag: str = "improved_2_v1",
    batch_id: str | None = None,
    trace_dir: Path | None = None,
    result_path: Path | None = None,
    manifest_path: Path | None = None,
    write_manifest: bool = True,
    controller_commit: str | None = None,
) -> tuple[dict[str, Any], Path, Path | None]:
    now_utc = datetime.now(timezone.utc)
    date_tag = now_utc.strftime("%Y%m%d")
    resolved_batch_id = (
        batch_id
        or f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    )
    resolved_trace_dir = trace_dir or (
        PROJECT_ROOT / "runs" / f"fault-injection-{version_tag}" / resolved_batch_id
    )
    results_dir = PROJECT_ROOT / "experiments" / "results"
    manifests_dir = PROJECT_ROOT / "experiments" / "manifests"
    results_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for task_id, failure_phase in matrix:
        trace, trace_path = run_experiment(
            task_id=task_id,
            failure_phase=failure_phase,
            fail_on_call=fail_on_call,
            temperature=temperature,
            max_tokens=max_tokens,
            max_steps=max_steps,
            model_id=model_id,
            api_base=api_base,
            output_dir=resolved_trace_dir,
            batch_id=resolved_batch_id,
            experiment_label=f"real_qwen_fault_injection_batch_{version_tag}",
            version_tag=version_tag,
        )
        record = dict(trace["metrics"])
        record["trace"] = str(trace_path.relative_to(PROJECT_ROOT))
        records.append(record)

    summary = summarize_batch_metrics(records)
    git_meta = _git_metadata()
    resolved_result_path = result_path or (
        results_dir / f"{version_tag}_fault_injection_qwen_{resolved_batch_id}.json"
    )
    resolved_manifest_path = (
        manifest_path
        or (manifests_dir / f"{version_tag}_fault_injection_qwen_{date_tag}.json")
        if write_manifest
        else None
    )

    controller_module = sys.modules[ReactPlannerController.__module__]
    batch_payload = {
        "method": "improved_1_react",
        "version_tag": version_tag,
        "experiment": f"real_qwen_fault_injection_batch_{version_tag}",
        "model_used": True,
        "model_id": model_id,
        "server_endpoint": api_base,
        "smolagents_version": version("smolagents"),
        **git_meta,
        "controller_commit": controller_commit or git_meta.get("code_commit"),
        "controller_module_file": getattr(controller_module, "__file__", None),
        "controller_has_reconcile_tool": hasattr(
            ReactPlannerController, "reconcile_send_state"
        ),
        "batch_id": resolved_batch_id,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_file": "experiments/tasks.jsonl",
        "trajectory_root": str(resolved_trace_dir.relative_to(PROJECT_ROOT)),
        "result_file": str(resolved_result_path.relative_to(PROJECT_ROOT)),
        "model_parameters": {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_steps": max_steps,
        },
        "fault_injection_config": {
            "fail_on_call": fail_on_call,
            "matrix": [
                {"task_id": task_id, "failure_phase": phase or "none"}
                for task_id, phase in matrix
            ],
        },
        "prompt_template": CONTROLLED_PROMPT_TEMPLATE,
        "summary": summary,
        "records": records,
    }

    resolved_result_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_result_path.write_text(
        json.dumps(batch_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if resolved_manifest_path is not None:
        resolved_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_manifest_path.write_text(
            json.dumps(batch_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return batch_payload, resolved_result_path, resolved_manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run controlled real-Qwen fault-injection experiments"
    )
    parser.add_argument("--batch", action="store_true", help="Run the 5-case multi-task matrix")
    parser.add_argument("--version-tag", default="improved_2_v1")
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument("--result-path", type=Path, default=None)
    parser.add_argument("--no-manifest", action="store_true")
    parser.add_argument("--controller-commit", default=None)
    parser.add_argument("--expect-reconcile", choices=["true", "false"], default=None)
    parser.add_argument("--task-id", default="email_first_event_001")
    parser.add_argument(
        "--failure-phase",
        default="after_write",
        choices=["none", "before_write", "after_write"],
    )
    parser.add_argument("--fail-on-call", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=10)
    args = parser.parse_args()

    has_reconcile = hasattr(ReactPlannerController, "reconcile_send_state")
    if args.expect_reconcile == "true" and not has_reconcile:
        raise RuntimeError("预期加载包含 reconcile_send_state 的控制器，但当前模块不包含该方法")
    if args.expect_reconcile == "false" and has_reconcile:
        raise RuntimeError("预期加载无恢复版本的 Improved 1 控制器，但当前模块包含 reconcile_send_state")

    if args.batch:
        payload, result_path, manifest_path = run_batch(
            fail_on_call=args.fail_on_call,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_steps=args.max_steps,
            version_tag=args.version_tag,
            batch_id=args.batch_id,
            trace_dir=args.trace_dir,
            result_path=args.result_path,
            write_manifest=not args.no_manifest,
            controller_commit=args.controller_commit,
        )
        print(
            json.dumps(
                {
                    "batch_id": payload["batch_id"],
                    "controller_commit": payload["controller_commit"],
                    "controller_has_reconcile_tool": payload["controller_has_reconcile_tool"],
                    "result_path": str(result_path),
                    "manifest_path": str(manifest_path) if manifest_path else None,
                    "summary": payload["summary"],
                    "records": payload["records"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    phase = None if args.failure_phase == "none" else args.failure_phase
    trace, trace_path = run_experiment(
        task_id=args.task_id,
        failure_phase=phase,
        fail_on_call=args.fail_on_call,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_steps=args.max_steps,
        version_tag=args.version_tag,
    )
    print(
        json.dumps(
            {
                "trace_path": str(trace_path),
                "metrics": trace["metrics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
