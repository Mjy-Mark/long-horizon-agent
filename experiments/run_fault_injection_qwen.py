"""Run a controlled real-Qwen fault-injection reachability experiment.

Only the experiment task prompt is augmented; core recovery and controller
modules are used unchanged.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from smolagents import OpenAIModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.fault_injection import FaultInjectingSender
from experiments.run_task_set import BENCHMARK_ROOT, DEFAULT_TASKS_PATH, load_tasks
from verify_workbench_subset import verify_workbench_trace
from workbench_react_planner_agent import ReactPlannerController
from workbench_subset_agent import WorkbenchSubsetState


CONTROLLED_PROMPT_SUFFIX = """请查询 2023-11-30 全天的全部日历事件。

调用 search_events 时使用：
query=""
time_min="2023-11-30 00:00:00"
time_max="2023-11-30 23:59:59"

如果返回 candidate_completeness=incomplete，
不要重复相同的查询，应扩大查询范围。
确认目标事件后再发送邮件。"""


def build_controlled_task_prompt(base_instruction: str) -> str:
    return f"{base_instruction}\n\n{CONTROLLED_PROMPT_SUFFIX}"


def run_experiment(
    *,
    task_id: str = "email_first_event_001",
    failure_phase: str = "after_write",
    fail_on_call: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 256,
    max_steps: int = 10,
    model_id: str = "longagent-qwen",
    api_base: str = "http://127.0.0.1:8080/v1",
    output_dir: Path | None = None,
) -> tuple[dict, Path]:
    tasks = {task["task_id"]: task for task in load_tasks(DEFAULT_TASKS_PATH)}
    if task_id not in tasks:
        raise ValueError(f"未找到任务: {task_id}")
    task_record = tasks[task_id]
    controlled_prompt = build_controlled_task_prompt(task_record["instruction"])

    batch_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    trace_dir = output_dir or (PROJECT_ROOT / "runs" / "fault-injection-qwen")
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"{task_id}-{batch_id}.json"

    with tempfile.TemporaryDirectory(prefix="workbench-fault-qwen-") as tmp_dir:
        fresh_root = Path(tmp_dir) / "workbench_subset"
        shutil.copytree(BENCHMARK_ROOT, fresh_root)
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
                "experiment": "real_qwen_fault_injection_reachability",
                "batch_id": batch_id,
                "task_source": "experiments/tasks.jsonl",
                "base_instruction": task_record["instruction"],
                "prompt_override": CONTROLLED_PROMPT_SUFFIX,
                "fault_injection": {
                    "failure_phase": failure_phase,
                    "fail_on_call": fail_on_call,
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
                "verdict": verdict,
            }
        )

    trace_path.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return trace, trace_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled real-Qwen fault-injection reachability test")
    parser.add_argument("--task-id", default="email_first_event_001")
    parser.add_argument("--failure-phase", default="after_write", choices=["before_write", "after_write"])
    parser.add_argument("--fail-on-call", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=10)
    args = parser.parse_args()

    trace, trace_path = run_experiment(
        task_id=args.task_id,
        failure_phase=args.failure_phase,
        fail_on_call=args.fail_on_call,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_steps=args.max_steps,
    )
    tool_sequence = [call["tool"] for call in trace["tool_calls"]]
    summary = {
        "trace_path": str(trace_path),
        "tool_sequence": tool_sequence,
        "tool_calls": trace["tool_calls"],
        "fault_injection": trace["fault_injection"],
        "recovery_results": trace["recovery_results"],
        "recovery_decisions": trace["recovery_decisions"],
        "memory_status": trace["memory_snapshot"]["status"],
        "side_effect_status": trace["memory_snapshot"]["side_effect_status"],
        "retry_authorized": trace["memory_snapshot"]["retry_authorized"],
        "terminal_status": trace["terminal_status"],
        "agent_state": trace["agent_state"],
        "success": trace["success"],
        "emails_added_count": len(trace["final_state"]["emails_added"]),
        "verdict_task_success": trace["verdict"]["task_success"],
        "parse_diagnostics": {
            k: v for k, v in trace["parse_diagnostics"].items() if k != "parse_error_outputs"
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
