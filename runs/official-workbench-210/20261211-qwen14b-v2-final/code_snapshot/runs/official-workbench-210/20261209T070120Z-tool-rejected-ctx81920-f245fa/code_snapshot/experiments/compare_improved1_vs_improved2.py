"""Run a same-condition fault-injection comparison between Improved 1 and Improved 2 v2.

Improved 1 is loaded in an isolated subprocess from the frozen pre-recovery git
commit (default: 9431a4b) so its original system prompt, TaskMemory,
ExecutionMonitor, and ProgressMonitor run unmodified.  Improved 2 v2 runs in a
separate subprocess from the current repository HEAD.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from experiments.run_fault_injection_qwen import (
    CONTROLLED_PROMPT_TEMPLATE,
    DEFAULT_BATCH_MATRIX,
)

IMPROVED_1_FROZEN_COMMIT = "9431a4b"
IMPROVED_1_FROZEN_FILES = (
    "workbench_react_planner_agent.py",
    "planning_memory.py",
    "execution_monitor.py",
)


def _git_rev_parse(ref: str) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", ref],
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()


def _extract_frozen_files(commit: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for filename in IMPROVED_1_FROZEN_FILES:
        content = subprocess.check_output(
            ["git", "show", f"{commit}:{filename}"],
            cwd=PROJECT_ROOT,
            text=True,
        )
        (destination / filename).write_text(content, encoding="utf-8")


def _run_method_subprocess(
    *,
    version_tag: str,
    controller_commit: str,
    expect_reconcile: bool,
    batch_id: str,
    trace_dir: Path,
    result_path: Path,
    pythonpath_entries: list[str],
    fail_on_call: int,
    temperature: float,
    max_tokens: int,
    max_steps: int,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "experiments" / "run_fault_injection_qwen.py"),
        "--batch",
        "--version-tag",
        version_tag,
        "--batch-id",
        batch_id,
        "--trace-dir",
        str(trace_dir),
        "--result-path",
        str(result_path),
        "--no-manifest",
        "--controller-commit",
        controller_commit,
        "--expect-reconcile",
        "true" if expect_reconcile else "false",
        "--fail-on-call",
        str(fail_on_call),
        "--temperature",
        str(temperature),
        "--max-tokens",
        str(max_tokens),
        "--max-steps",
        str(max_steps),
    ]
    subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=True)
    return json.loads(result_path.read_text(encoding="utf-8"))


def run_comparison(
    *,
    improved1_commit: str = IMPROVED_1_FROZEN_COMMIT,
    fail_on_call: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 256,
    max_steps: int = 10,
) -> tuple[dict[str, Any], Path, Path]:
    now_utc = datetime.now(timezone.utc)
    date_tag = now_utc.strftime("%Y%m%d")
    batch_id = f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"

    improved1_full_commit = _git_rev_parse(improved1_commit)
    improved2_full_commit = _git_rev_parse("HEAD")

    batch_trace_root = (
        PROJECT_ROOT / "runs" / "compare-improved1-vs-improved2-v2" / batch_id
    )
    results_dir = PROJECT_ROOT / "experiments" / "results"
    manifests_dir = PROJECT_ROOT / "experiments" / "manifests"
    results_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    improved1_result_path = (
        results_dir / f"compare_part_improved_1_qwen_{batch_id}.json"
    )
    improved2_result_path = (
        results_dir / f"compare_part_improved_2_v2_qwen_{batch_id}.json"
    )

    with tempfile.TemporaryDirectory(prefix="improved1-frozen-") as tmp_dir:
        frozen_dir = Path(tmp_dir)
        _extract_frozen_files(improved1_full_commit, frozen_dir)
        improved1_payload = _run_method_subprocess(
            version_tag="improved_1",
            controller_commit=improved1_full_commit,
            expect_reconcile=False,
            batch_id=batch_id,
            trace_dir=batch_trace_root / "improved_1",
            result_path=improved1_result_path,
            pythonpath_entries=[str(frozen_dir), str(PROJECT_ROOT)],
            fail_on_call=fail_on_call,
            temperature=temperature,
            max_tokens=max_tokens,
            max_steps=max_steps,
        )

    improved2_payload = _run_method_subprocess(
        version_tag="improved_2_v2",
        controller_commit=improved2_full_commit,
        expect_reconcile=True,
        batch_id=batch_id,
        trace_dir=batch_trace_root / "improved_2_v2",
        result_path=improved2_result_path,
        pythonpath_entries=[str(PROJECT_ROOT)],
        fail_on_call=fail_on_call,
        temperature=temperature,
        max_tokens=max_tokens,
        max_steps=max_steps,
    )

    paired_cases: list[dict[str, Any]] = []
    for r1, r2 in zip(improved1_payload["records"], improved2_payload["records"]):
        paired_cases.append(
            {
                "task_id": r1["task_id"],
                "failure_phase": r1["failure_phase"],
                "improved_1": r1,
                "improved_2_v2": r2,
            }
        )

    result_path = (
        results_dir / f"compare_improved1_vs_improved2_v2_qwen_{batch_id}.json"
    )
    manifest_path = (
        manifests_dir / f"compare_improved1_vs_improved2_v2_qwen_{date_tag}.json"
    )

    comparison = {
        "experiment": "compare_improved_1_vs_improved_2_v2_fault_injection_qwen",
        "batch_id": batch_id,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_used": True,
        "model_id": improved2_payload["model_id"],
        "server_endpoint": improved2_payload["server_endpoint"],
        "smolagents_version": improved2_payload["smolagents_version"],
        "model_parameters": {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_steps": max_steps,
        },
        "fault_injection_config": {
            "fail_on_call": fail_on_call,
            "matrix": [
                {"task_id": task_id, "failure_phase": phase or "none"}
                for task_id, phase in DEFAULT_BATCH_MATRIX
            ],
        },
        "prompt_template": CONTROLLED_PROMPT_TEMPLATE,
        "trajectory_root": str(batch_trace_root.relative_to(PROJECT_ROOT)),
        "result_file": str(result_path.relative_to(PROJECT_ROOT)),
        "methods": {
            "improved_1": {
                "controller_commit": improved1_full_commit,
                "controller_has_reconcile_tool": improved1_payload[
                    "controller_has_reconcile_tool"
                ],
                "part_result_file": str(improved1_result_path.relative_to(PROJECT_ROOT)),
                "summary": improved1_payload["summary"],
            },
            "improved_2_v2": {
                "controller_commit": improved2_full_commit,
                "controller_has_reconcile_tool": improved2_payload[
                    "controller_has_reconcile_tool"
                ],
                "part_result_file": str(improved2_result_path.relative_to(PROJECT_ROOT)),
                "summary": improved2_payload["summary"],
            },
        },
        "paired_cases": paired_cases,
    }

    result_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return comparison, result_path, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare frozen Improved 1 vs Improved 2 v2 under identical fault injection"
    )
    parser.add_argument("--improved1-commit", default=IMPROVED_1_FROZEN_COMMIT)
    parser.add_argument("--fail-on-call", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=10)
    args = parser.parse_args()

    comparison, result_path, manifest_path = run_comparison(
        improved1_commit=args.improved1_commit,
        fail_on_call=args.fail_on_call,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_steps=args.max_steps,
    )
    print(
        json.dumps(
            {
                "batch_id": comparison["batch_id"],
                "result_path": str(result_path),
                "manifest_path": str(manifest_path),
                "methods": {
                    name: {
                        "controller_commit": info["controller_commit"],
                        "controller_has_reconcile_tool": info[
                            "controller_has_reconcile_tool"
                        ],
                        "summary": info["summary"],
                    }
                    for name, info in comparison["methods"].items()
                },
                "paired_cases": comparison["paired_cases"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
