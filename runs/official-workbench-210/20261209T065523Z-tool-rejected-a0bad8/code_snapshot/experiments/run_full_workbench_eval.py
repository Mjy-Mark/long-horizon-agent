"""Run official full 210-task WorkBench multi_domain evaluation.

Evaluates Baseline, Improved 1, and Improved 2 v2 on the exact same 210
official WorkBench `multi_domain` tasks using standard inputs (no per-task
prompt overrides) and scores every run with the official WorkBench evaluator
(`src.evals.evaluation.is_correct` and `has_side_effects`).
"""

from __future__ import annotations

import argparse
import ast
import csv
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
    WORKBENCH_REPO,
    ensure_workbench_on_path,
    resolve_task_tools,
    run_full_workbench_task,
)

OFFICIAL_TASKS_CSV = (
    WORKBENCH_REPO
    / "data"
    / "processed"
    / "tasks_and_outcomes"
    / "multi_domain_tasks_and_outcomes.csv"
)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return None


def _run_one_indexed_task(
    *,
    index: int,
    row: dict[str, Any],
    method: str,
    model_name: str,
    tool_selection: str,
    datetime_prefix: str,
    max_iterations: int,
    temperature: float,
) -> dict[str, Any]:
    ensure_workbench_on_path()
    from src.tools.state import reset_state

    reset_state()
    domains = ast.literal_eval(row["domains"])
    tools = resolve_task_tools(domains, tool_selection=tool_selection)
    try:
        res = run_full_workbench_task(
            method=method,
            model_name=model_name,
            tools=tools,
            task=row["task"],
            datetime_prefix=datetime_prefix,
            max_iterations=max_iterations,
            temperature=temperature,
        )
    except Exception as exc:
        res = {
            "method": method,
            "task": row["task"],
            "output": "",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": 0.0,
            "function_calls": [],
            "mutating_function_calls": [],
            "planner_output": None,
            "steps": [],
            "agent_steps": 0,
            "total_tool_calls": 0,
            "read_tool_calls": 0,
            "side_effect_tool_calls": 0,
            "admitted_side_effect_calls": 0,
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
    finally:
        reset_state()

    # Drop large full table snapshots from 210-task batch memory; official scoring replays actions.
    res.pop("final_state_snapshot", None)
    res["index"] = index
    res["domains"] = domains
    res["base_template"] = row.get("base_template", "")
    res["ground_truth_actions"] = ast.literal_eval(row["outcome"])
    return res


def score_official_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score predictions using the exact official WorkBench evaluator."""
    ensure_workbench_on_path()
    from src.evals.evaluation import has_side_effects, is_correct
    from src.tools.state import reset_state

    orig_cwd = os.getcwd()
    os.chdir(WORKBENCH_REPO)
    try:
        num_correct = 0
        num_incorrect = 0
        num_side_effects = 0
        num_errors_without_side_effects = 0
        num_correct_no_actions = 0
        num_incorrect_no_actions = 0
        num_correct_non_zero = 0
        num_incorrect_non_zero = 0
        num_correct_two_plus = 0
        num_incorrect_two_plus = 0
        num_framework_errors = 0

        for rec in records:
            pred = rec["function_calls"]
            gt = rec["ground_truth_actions"]
            err = rec["error"] or ""
            reset_state()
            correct_state = bool(is_correct(pred, gt, ""))
            correct = correct_state and not err
            side_effect = bool(has_side_effects(pred, correct_state))
            reset_state()

            rec["official_correct"] = correct
            rec["official_side_effect"] = side_effect
            if err:
                num_framework_errors += 1
            if correct:
                num_correct += 1
            else:
                num_incorrect += 1
                if side_effect:
                    num_side_effects += 1
                else:
                    num_errors_without_side_effects += 1

            if len(gt) == 0:
                if correct:
                    num_correct_no_actions += 1
                else:
                    num_incorrect_no_actions += 1
            else:
                if correct:
                    num_correct_non_zero += 1
                else:
                    num_incorrect_non_zero += 1
            if len(gt) >= 2:
                if correct:
                    num_correct_two_plus += 1
                else:
                    num_incorrect_two_plus += 1

        total = len(records)

        def _pct(n: int, d: int) -> float:
            return round(100.0 * n / d, 2) if d else 0.0

        def _avg(values: list[int | float]) -> float:
            return round(sum(values) / len(values), 3) if values else 0.0

        no_act_total = num_correct_no_actions + num_incorrect_no_actions
        non_zero_total = num_correct_non_zero + num_incorrect_non_zero
        two_plus_total = num_correct_two_plus + num_incorrect_two_plus

        return {
            "total_tasks": total,
            "num_correct": num_correct,
            "official_accuracy_pct": _pct(num_correct, total),
            "task_success_rate": round(num_correct / total, 4) if total else 0.0,
            "num_incorrect": num_incorrect,
            "errors_without_side_effects": num_errors_without_side_effects,
            "errors_without_side_effects_pct": _pct(num_errors_without_side_effects, total),
            "errors_with_side_effects": num_side_effects,
            "errors_with_side_effects_pct": _pct(num_side_effects, total),
            "num_framework_errors": num_framework_errors,
            "no_action_tasks": {
                "correct": num_correct_no_actions,
                "total": no_act_total,
                "accuracy_pct": _pct(num_correct_no_actions, no_act_total),
            },
            "non_zero_action_tasks": {
                "correct": num_correct_non_zero,
                "total": non_zero_total,
                "accuracy_pct": _pct(num_correct_non_zero, non_zero_total),
            },
            "two_or_more_action_tasks": {
                "correct": num_correct_two_plus,
                "total": two_plus_total,
                "accuracy_pct": _pct(num_correct_two_plus, two_plus_total),
            },
            "avg_tool_calls": _avg([r["total_tool_calls"] for r in records]),
            "avg_read_tool_calls": _avg([r["read_tool_calls"] for r in records]),
            "avg_side_effect_tool_calls": _avg([r["side_effect_tool_calls"] for r in records]),
            "avg_admitted_side_effect_calls": _avg([r["admitted_side_effect_calls"] for r in records]),
            "total_blocked_side_effect_calls": sum(r["blocked_side_effect_calls"] for r in records),
            "total_reconciliation_calls": sum(r["reconciliation_calls"] for r in records),
            "avg_agent_steps": _avg([r["agent_steps"] for r in records]),
            "total_parse_errors": sum(r["parse_errors"] for r in records),
            "total_elapsed_seconds": round(sum(r["elapsed_seconds"] for r in records), 2),
        }
    finally:
        os.chdir(orig_cwd)


def evaluate_method(
    *,
    method: str,
    model_name: str = "longagent-qwen",
    tool_selection: str = "domains_mapped",
    workers: int = 4,
    max_iterations: int = 15,
    temperature: float = 0.0,
    limit: int | None = None,
    batch_id: str | None = None,
    resume: bool = True,
) -> tuple[dict[str, Any], Path, Path]:
    ensure_workbench_on_path()
    orig_cwd = os.getcwd()
    os.chdir(WORKBENCH_REPO)
    try:
        from src.data_generation.data_generation_utils import HARDCODED_CURRENT_TIME
        from src.tools.state import reset_state

        # Pre-warm pristine CSV state on main thread before spawning workers.
        reset_state()

        tasks_df = pd.read_csv(OFFICIAL_TASKS_CSV, dtype=str)
        if limit is not None:
            tasks_df = tasks_df.iloc[:limit].copy()
        rows = tasks_df.to_dict(orient="records")

        datetime_prefix = (
            f"Today's date is {HARDCODED_CURRENT_TIME.strftime('%A')}, {HARDCODED_CURRENT_TIME.date()} "
            f"and the current time is {HARDCODED_CURRENT_TIME.time()}. "
            f"Remember the current date and time when completing tasks. "
            f"Meetings must not start before 9am or end after 6pm."
        )

        now_utc = datetime.now(timezone.utc)
        resolved_batch_id = (
            batch_id or f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
        )
        run_dir = PROJECT_ROOT / "runs" / "official-workbench-210" / resolved_batch_id
        run_dir.mkdir(parents=True, exist_ok=True)
        csv_path = run_dir / f"{method}_predictions.csv"
        traces_path = run_dir / f"{method}_traces.json"
        ckpt_path = run_dir / f"{method}_checkpoint.jsonl"

        completed_by_idx: dict[int, dict[str, Any]] = {}
        if resume and ckpt_path.exists():
            for line in ckpt_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                completed_by_idx[int(item["index"])] = item
            if completed_by_idx:
                print(
                    f"[{method}] Resumed {len(completed_by_idx)}/{len(rows)} tasks from {ckpt_path.name}",
                    flush=True,
                )

        pending = [(idx, row) for idx, row in enumerate(rows) if idx not in completed_by_idx]
        t0 = time.time()
        with ckpt_path.open("a", encoding="utf-8") as ckpt_file:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(
                        _run_one_indexed_task,
                        index=idx,
                        row=row,
                        method=method,
                        model_name=model_name,
                        tool_selection=tool_selection,
                        datetime_prefix=datetime_prefix,
                        max_iterations=max_iterations,
                        temperature=temperature,
                    )
                    for idx, row in pending
                ]
                for fut in as_completed(futures):
                    item = fut.result()
                    completed_by_idx[int(item["index"])] = item
                    ckpt_file.write(json.dumps(item, ensure_ascii=False) + "\n")
                    ckpt_file.flush()
                    n_done = len(completed_by_idx)
                    if n_done % 20 == 0 or n_done == len(rows):
                        elapsed = time.time() - t0
                        print(
                            f"[{method}] Progress: {n_done}/{len(rows)} ({elapsed:.1f}s elapsed)",
                            flush=True,
                        )

        completed = [completed_by_idx[i] for i in sorted(completed_by_idx)]
        wall_seconds = round(time.time() - t0, 2)
    finally:
        os.chdir(orig_cwd)

    summary = score_official_records(completed)
    summary["wall_clock_seconds"] = wall_seconds

    # Save official WorkBench-compatible predictions CSV.
    csv_rows = [
        {
            "task": r["task"],
            "function_calls": str(r["function_calls"]),
            "full_response": r["output"],
            "error": r["error"],
        }
        for r in completed
    ]
    pd.DataFrame(
        csv_rows, columns=pd.Index(["task", "function_calls", "full_response", "error"])
    ).to_csv(csv_path, index=False, quoting=csv.QUOTE_ALL)

    traces_path.write_text(
        json.dumps(completed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    results_dir = PROJECT_ROOT / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = (
        results_dir
        / f"official_workbench_210_{method}_{resolved_batch_id}.json"
    )
    payload = {
        "benchmark": "WorkBench-multi_domain-official-v2",
        "method": method,
        "model_id": model_name,
        "tool_selection": tool_selection,
        "workers": workers,
        "max_iterations": max_iterations,
        "temperature": temperature,
        "limit": limit,
        "batch_id": resolved_batch_id,
        "code_commit": _git_commit(),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "official_tasks_csv": str(OFFICIAL_TASKS_CSV.relative_to(PROJECT_ROOT)),
        "predictions_csv": str(csv_path.relative_to(PROJECT_ROOT)),
        "traces_json": str(traces_path.relative_to(PROJECT_ROOT)),
        "summary": summary,
    }
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload, result_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run official 210-task WorkBench multi_domain evaluation"
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["baseline"],
        choices=["baseline", "improved_1", "improved_2_v2", "improved_3"],
    )
    parser.add_argument("--model", default="longagent-qwen")
    parser.add_argument(
        "--tool-selection",
        default="domains_mapped",
        choices=["domains_mapped", "all"],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-iterations", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-id", default=None)
    args = parser.parse_args()

    now_utc = datetime.now(timezone.utc)
    batch_id = args.batch_id or f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    date_tag = now_utc.strftime("%Y%m%d")

    all_results: dict[str, Any] = {}
    for method in args.methods:
        payload, result_path, _ = evaluate_method(
            method=method,
            model_name=args.model,
            tool_selection=args.tool_selection,
            workers=args.workers,
            max_iterations=args.max_iterations,
            temperature=args.temperature,
            limit=args.limit,
            batch_id=batch_id,
        )
        all_results[method] = {
            "result_file": str(result_path.relative_to(PROJECT_ROOT)),
            "predictions_csv": payload["predictions_csv"],
            "summary": payload["summary"],
        }

    manifest_path = None
    if args.limit is None:
        manifests_dir = PROJECT_ROOT / "experiments" / "manifests"
        manifests_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_".join(args.methods)
        manifest_path = (
            manifests_dir / f"official_workbench_210_{suffix}_{date_tag}.json"
        )
        manifest_payload = {
            "benchmark": "WorkBench-multi_domain-official-v2",
            "batch_id": batch_id,
            "model_id": args.model,
            "tool_selection": args.tool_selection,
            "max_iterations": args.max_iterations,
            "temperature": args.temperature,
            "code_commit": _git_commit(),
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "methods": all_results,
        }
        manifest_path.write_text(
            json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "batch_id": batch_id,
                "manifest_path": str(manifest_path) if manifest_path else None,
                "methods": all_results,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
