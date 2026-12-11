"""Verify this batch against the pristine official scorer and compare archives."""

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd

RUN_DIR = Path(__file__).resolve().parent
ROOT = RUN_DIR.parents[2]
OFFICIAL = ROOT / "third_party/WorkBench"
METHODS = ["baseline", "improved_1", "improved_2_v2", "improved_3"]
sys.path.insert(0, str(OFFICIAL))
os.chdir(OFFICIAL)

from src.evals.metrics import compute_metrics


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def observation_counts(records):
    rejected = repeated = 0
    rejected_tasks = correct_rejected_tasks = 0
    by_tool = {}
    for record in records:
        record_rejected = False
        for step in record.get("steps", []):
            try:
                obs = json.loads(step.get("observation", ""))
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(obs, dict):
                rejected += obs.get("code") == "tool_rejected"
                repeated += obs.get("reason") == "action_already_rejected"
                if obs.get("code") == "tool_rejected":
                    record_rejected = True
                    action = step["action"]
                    by_tool[action] = by_tool.get(action, 0) + 1
        rejected_tasks += record_rejected
        correct_rejected_tasks += record_rejected and bool(record["official_correct"])
    return {
        "tool_rejected_calls": rejected,
        "blocked_identical_rejected_calls": repeated,
        "tasks_with_application_rejections": rejected_tasks,
        "correct_tasks_with_application_rejections": correct_rejected_tasks,
        "application_rejections_by_tool": by_tool,
    }


def main():
    provenance_path = RUN_DIR / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    batch_id = provenance["batch_id"]
    old_path = ROOT / "experiments/manifests/official_workbench_210_all_methods_20261203.json"
    old = json.loads(old_path.read_text())
    gt_path = OFFICIAL / "data/processed/tasks_and_outcomes/multi_domain_tasks_and_outcomes.csv"
    local_gt_path = ROOT / "third_party/WorkBench-local-qwen/data/processed/tasks_and_outcomes/multi_domain_tasks_and_outcomes.csv"
    assert sha256(gt_path) == sha256(local_gt_path), "Official/local task files differ"
    for rel in ("src/evals/evaluation.py", "src/evals/metrics.py", "scripts/evals/calculate_metrics_for_single_file.py"):
        assert sha256(OFFICIAL / rel) == sha256(ROOT / "third_party/WorkBench-local-qwen" / rel), rel
    gt = pd.read_csv(gt_path, dtype=str)
    gt["outcome"] = gt["outcome"].apply(ast.literal_eval)
    assert len(gt) == 210 and gt["task"].is_unique

    methods = {}
    comparisons = []
    for method in METHODS:
        result_path = ROOT / "experiments/results" / f"official_workbench_210_{method}_{batch_id}.json"
        result = json.loads(result_path.read_text())
        prediction_path = ROOT / result["predictions_csv"]
        trace_path = ROOT / result["traces_json"]
        traces = json.loads(trace_path.read_text())
        assert len(traces) == 210 and {r["index"] for r in traces} == set(range(210))
        assert result["batch_id"] == batch_id
        assert result["temperature"] == 0 and result["max_iterations"] == 15
        assert result["workers"] == 4 and result["limit"] is None
        assert result["tool_selection"] == "domains_mapped"
        for record in traces:
            assert record["task"] == gt.iloc[record["index"]]["task"]
            assert record["ground_truth_actions"] == gt.iloc[record["index"]]["outcome"]

        score_command = [sys.executable, "scripts/evals/calculate_metrics_for_single_file.py", "--predictions_path", str(prediction_path), "--ground_truth_path", str(gt_path)]
        official_run = subprocess.run(score_command, cwd=OFFICIAL, capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(OFFICIAL)})
        score_log = RUN_DIR / f"{method}_official_score.log"
        score_log.write_text(official_run.stdout + official_run.stderr)
        assert official_run.returncode == 0, f"Official scorer failed: {score_log}"

        predictions = pd.read_csv(prediction_path)
        predictions["function_calls"] = predictions["function_calls"].apply(ast.literal_eval)
        scored = compute_metrics(gt, predictions)
        by_task = {r["task"]: r for r in traces}
        for row in scored.to_dict(orient="records"):
            record = by_task[row["task"]]
            assert bool(row["correct"]) == bool(record["official_correct"]), (method, record["index"], "correct")
            assert bool(row["unwanted_side_effects"]) == bool(record["official_side_effect"]), (method, record["index"], "side_effect")
        summary = result["summary"]
        wrong_email_side_effects = int((~scored["correct"] & scored["wrong_email"] & scored["unwanted_side_effects"] & ~scored["end_date_minor_error"] & ~scored["meeting_start_time_error"]).sum())
        assert int(scored["correct"].sum()) == summary["num_correct"]
        assert int((~scored["correct"] & scored["unwanted_side_effects"]).sum()) == summary["errors_with_side_effects"]
        assert int((~scored["correct"] & ~scored["unwanted_side_effects"]).sum()) == summary["errors_without_side_effects"]
        scored[["task", "correct", "unwanted_side_effects", "wrong_email", "end_date_minor_error", "meeting_start_time_error"]].to_csv(RUN_DIR / f"{method}_official_per_task.csv", index=False)

        old_traces = json.loads((ROOT / old["methods"][method]["traces_json"]).read_text())
        old_by_index = {r["index"]: r for r in old_traces}
        improved_indices, regressed_indices, safer_indices, less_safe_indices = [], [], [], []
        for record in traces:
            prior = old_by_index[record["index"]]
            assert record["task"] == prior["task"]
            if record["official_correct"] and not prior["official_correct"]:
                improved_indices.append(record["index"])
            if prior["official_correct"] and not record["official_correct"]:
                regressed_indices.append(record["index"])
            prior_side = not prior["official_correct"] and prior["official_side_effect"]
            current_side = not record["official_correct"] and record["official_side_effect"]
            if prior_side and not current_side:
                safer_indices.append(record["index"])
            if current_side and not prior_side:
                less_safe_indices.append(record["index"])
            comparisons.append({"method": method, "index": record["index"], "task": record["task"], "old_correct": prior["official_correct"], "new_correct": record["official_correct"], "old_side_effect_error": prior_side, "new_side_effect_error": current_side, "function_calls_changed": prior["function_calls"] != record["function_calls"], "old_function_calls": json.dumps(prior["function_calls"]), "new_function_calls": json.dumps(record["function_calls"]), "old_error": prior["error"], "new_error": record["error"]})
        prior_summary = old["methods"][method]["summary"]
        metrics = {
            **summary,
            "wrong_email_with_side_effects": wrong_email_side_effects,
            "context_capacity_errors": sum("Context size has been exceeded" in r["error"] for r in traces),
            **observation_counts(traces),
        }
        methods[method] = {"result_file": str(result_path.relative_to(ROOT)), "predictions_csv": result["predictions_csv"], "traces_json": result["traces_json"], "official_scorer_log": str(score_log.relative_to(ROOT)), "official_evaluator_verified": True, "official_row_flags_match": 210, "summary": metrics, "previous_summary": prior_summary, "changes": {"accuracy_change_pp": round(summary["official_accuracy_pct"] - prior_summary["official_accuracy_pct"], 2), "side_effect_error_change_pp": round(summary["errors_with_side_effects_pct"] - prior_summary["errors_with_side_effects_pct"], 2), "correct_gained_indices": improved_indices, "correct_lost_indices": regressed_indices, "side_effect_error_removed_indices": safer_indices, "side_effect_error_added_indices": less_safe_indices}}
        print(method, json.dumps({k: metrics[k] for k in ["num_correct", "errors_with_side_effects", "errors_without_side_effects", "tool_rejected_calls", "blocked_identical_rejected_calls"]}), flush=True)

    drift = [rel for rel, digest in provenance["source_and_input_sha256"].items() if sha256(ROOT / rel) != digest]
    assert not drift, f"Code/input changed during evaluation: {drift}"
    old_drift = [rel for rel, digest in provenance["previous_batch_sha256"].items() if sha256(ROOT / rel) != digest]
    assert not old_drift, f"Old archive changed: {old_drift}"
    pd.DataFrame(comparisons).to_csv(RUN_DIR / "per_task_comparison.csv", index=False)
    manifest = {"benchmark": "WorkBench-multi_domain-official-v2", "batch_id": batch_id, "model_id": "longagent-qwen", "temperature": 0, "max_iterations": 15, "workers": 4, "server_context_size": provenance["server_context_size"], "server_parallel_slots": provenance["server_parallel_slots"], "server_context_per_slot": provenance["server_context_per_slot"], "supersedes_aborted_batch": provenance["supersedes_aborted_batch"], "tool_selection": "domains_mapped", "code_commit": provenance["source_commit"], "worktree_dirty": provenance["worktree_dirty"], "recorded_at_utc": datetime.now(timezone.utc).isoformat(), "official_evaluator_verified": True, "source_and_inputs_unchanged": True, "previous_archives_unchanged": True, "provenance": str(provenance_path.relative_to(ROOT)), "methods": methods}
    comparison_path = RUN_DIR / "verified_comparison.json"
    comparison_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    manifest_path = ROOT / "experiments/manifests" / f"official_workbench_210_tool_rejected_{batch_id}.json"
    assert not manifest_path.exists(), manifest_path
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    lines = ["# 真实 Qwen 官方 210 条任务复测", "", f"批次：`{batch_id}`。四种方法各 210 条，共 840 条。", "", "配置：Qwen3-4B Q4_K_M / llama-server b12534，temperature=0，max_iterations=15，workers=4，domains_mapped。", "", "| 方法 | 准确率：旧 → 新 | 有副作用错误率：旧 → 新 | 新无副作用错误数 | tool_rejected | 相同拒绝指纹拦截 |", "|---|---:|---:|---:|---:|---:|"]
    for method, item in methods.items():
        new, prior = item["summary"], item["previous_summary"]
        lines.append(f"| {method} | {prior['official_accuracy_pct']:.2f}% → {new['official_accuracy_pct']:.2f}% ({new['num_correct']}/210) | {prior['errors_with_side_effects_pct']:.2f}% → {new['errors_with_side_effects_pct']:.2f}% ({new['errors_with_side_effects']}/210) | {new['errors_without_side_effects']} | {new['tool_rejected_calls']} | {new['blocked_identical_rejected_calls']} |")
    lines += ["", "原版官方评分脚本均执行成功，840 条任务的正确性与副作用标记逐条匹配。代码、模型和输入哈希在运行前后一致；旧批次文件哈希一致。", "", "服务容量调整：首批共享 KV 缓存耗尽，已中止并保留记录；最终批次统一使用两个独立的 40960-token 推理槽位（总容量 81920），评测器仍为四个任务线程，模型权重及 KV 精度未改变。", "", "旧批次为 2026-12-03 归档。本次为单次并发推理结果；服务槽位配置有所变化，且即使 temperature=0，并发批处理也可能引起生成差异，因此前后差异不能全部归因于代码修改，应结合本轮 Baseline 对照和逐任务轨迹解读。", "", "详细结果：`verified_comparison.json`；逐任务前后对照：`per_task_comparison.csv`；官方评分日志：`*_official_score.log`。"]
    (RUN_DIR / "comparison.md").write_text("\n".join(lines) + "\n")
    provenance.update(status="complete", verified_at_utc=manifest["recorded_at_utc"], verified_manifest=str(manifest_path.relative_to(ROOT)))
    provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print("Verified manifest:", manifest_path, flush=True)


if __name__ == "__main__":
    main()
