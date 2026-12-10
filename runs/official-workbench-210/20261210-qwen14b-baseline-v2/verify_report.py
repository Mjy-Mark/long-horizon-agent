import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path('/home/mark/mydata/ws/long-horizon-agent')
RUN = ROOT / 'runs/official-workbench-210/20261210-qwen14b-baseline-v2'
OFFICIAL = ROOT / 'third_party/WorkBench'
sys.path.insert(0, str(OFFICIAL))
os.chdir(OFFICIAL)
from src.evals.evaluation import has_side_effects, is_correct
from src.tools.state import reset_state


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


metadata = json.loads((RUN / 'provenance.json').read_text())
status = json.loads((RUN / 'process_status.json').read_text())
assert status['returncode'] == 0 and status['state'] == 'evaluation_finished'
original_csv = OFFICIAL / 'data/processed/tasks_and_outcomes/multi_domain_tasks_and_outcomes.csv'
local_csv = ROOT / 'third_party/WorkBench-local-qwen/data/processed/tasks_and_outcomes/multi_domain_tasks_and_outcomes.csv'
assert sha(original_csv) == sha(local_csv)
with original_csv.open() as stream:
    tasks = list(csv.DictReader(stream))
assert len(tasks) == 210
for relative, digest in metadata['source_and_input_sha256'].items():
    assert sha(ROOT / relative) == digest, relative
for relative, digest in metadata['historical_artifacts_sha256'].items():
    assert sha(ROOT / relative) == digest, relative
checkpoint = RUN / 'baseline_checkpoint.jsonl'
prefix = checkpoint.read_bytes()[:metadata['initial_checkpoint_size']]
assert hashlib.sha256(prefix).hexdigest() == metadata['initial_checkpoint_sha256']
assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == metadata['git_commit']

verified = []
all_records = {}
payloads = {}
diagnostics = {}
for method in ('baseline', 'improved_2_v2'):
    result_file = ROOT / 'experiments/results' / f'official_workbench_210_{method}_{RUN.name}.json'
    payload = json.loads(result_file.read_text())
    assert payload['method'] == method and payload['batch_id'] == RUN.name
    assert payload['workers'] == 2 and payload['max_iterations'] == 15 and payload['temperature'] == 0
    assert payload['model_id'] == 'longagent-qwen' and payload['tool_selection'] == 'domains_mapped'
    assert payload['code_commit'] == metadata['git_commit'] and payload['limit'] is None
    records = json.loads((ROOT / payload['traces_json']).read_text())
    assert len(records) == 210 and [r['index'] for r in records] == list(range(210))
    with (ROOT / payload['predictions_csv']).open() as stream:
        predictions = list(csv.DictReader(stream))
    assert len(predictions) == 210
    checkpoints = [json.loads(line) for line in (RUN / f'{method}_checkpoint.jsonl').read_text().splitlines() if line.strip()]
    assert len(checkpoints) == 210 and len({r['index'] for r in checkpoints}) == 210
    by_index = {r['index']: r for r in checkpoints}
    categories = {'context_limit': [], 'iteration_limit': [], 'other_error': [], 'read_email_blocks': 0, 'block_reasons': {}, 'tool_rejections': 0}
    for index, (record, prediction) in enumerate(zip(records, predictions)):
        assert record['task'] == tasks[index]['task'] == prediction['task']
        assert record['ground_truth_actions'] == ast.literal_eval(tasks[index]['outcome'])
        assert record['function_calls'] == ast.literal_eval(prediction['function_calls'])
        assert record['output'] == prediction['full_response'] and record['error'] == prediction['error']
        assert record.get('subgoal_state') is None
        if method == 'baseline':
            assert record.get('verified_facts') is None and record['planner_output'] is None
        assert {k: v for k, v in record.items() if k not in ('official_correct', 'official_side_effect')} == by_index[index]
        reset_state()
        state_correct = bool(is_correct(record['function_calls'], record['ground_truth_actions'], ''))
        correct = state_correct and not record['error']
        side_effect = bool(has_side_effects(record['function_calls'], state_correct))
        reset_state()
        assert bool(correct) == record['official_correct'], (method, index, 'correct')
        assert side_effect == record['official_side_effect'], (method, index, 'side_effect')
        error = record['error'] or ''
        if error:
            category = 'context_limit' if 'context' in error.lower() else 'iteration_limit' if 'iteration limit' in error.lower() else 'other_error'
            categories[category].append(index)
        for step in record['steps']:
            try:
                observation = json.loads(step['observation'])
            except (ValueError, TypeError):
                continue
            if not isinstance(observation, dict):
                continue
            if observation.get('code') == 'blocked':
                reason = observation.get('reason', '')
                categories['block_reasons'][reason] = categories['block_reasons'].get(reason, 0) + 1
                if reason == 'ungrounded_read_email_argument':
                    categories['read_email_blocks'] += 1
            if observation.get('code') == 'tool_rejected':
                categories['tool_rejections'] += 1
        verified.append({
            'method': method, 'index': index, 'official_correct': bool(correct),
            'official_side_effect': side_effect, 'framework_success': record['framework_success'],
            'error': error, 'gt_actions': len(record['ground_truth_actions']),
            'total_tool_calls': record['total_tool_calls'], 'read_tool_calls': record['read_tool_calls'],
            'blocked_write_calls': record['blocked_side_effect_calls'],
            'reconciliation_calls': record['reconciliation_calls'],
        })
        if (index + 1) % 50 == 0:
            print(f'Official original evaluator verified {method}: {index + 1}/210', flush=True)
    assert sum(r['official_correct'] for r in records) == payload['summary']['num_correct']
    assert sum(r['official_side_effect'] for r in records) == payload['summary']['errors_with_side_effects']
    assert sum(bool(r['error']) for r in records) == payload['summary']['num_framework_errors']
    all_records[method] = records
    payloads[method] = payload
    diagnostics[method] = categories

baseline = all_records['baseline']
v2 = all_records['improved_2_v2']
paired = {
    'both_correct': [a['index'] for a, b in zip(baseline, v2) if a['official_correct'] and b['official_correct']],
    'only_v2_correct': [a['index'] for a, b in zip(baseline, v2) if not a['official_correct'] and b['official_correct']],
    'only_baseline_correct': [a['index'] for a, b in zip(baseline, v2) if a['official_correct'] and not b['official_correct']],
    'neither_correct': [a['index'] for a, b in zip(baseline, v2) if not a['official_correct'] and not b['official_correct']],
}
summary = {
    'batch_id': RUN.name, 'git_commit': metadata['git_commit'],
    'methods': {method: payload['summary'] for method, payload in payloads.items()},
    'diagnostics': diagnostics, 'paired_outcomes': paired,
    'verified_with_original_evaluator': len(verified),
    'preserved_historical_artifacts': len(metadata['historical_artifacts_sha256']),
    'source_and_input_hashes_verified': len(metadata['source_and_input_sha256']),
    'initial_baseline_checkpoint_prefix_preserved': True,
    'completed_at_utc': datetime.now(timezone.utc).isoformat(),
}
(RUN / 'verified_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
with (RUN / 'verified_cases.csv').open('w') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(verified[0]))
    writer.writeheader()
    writer.writerows(verified)
with (RUN / 'paired_comparison.csv').open('w') as stream:
    writer = csv.writer(stream)
    writer.writerow(['index', 'base_template', 'baseline_correct', 'v2_correct', 'baseline_side_effect', 'v2_side_effect', 'baseline_error', 'v2_error'])
    for a, b in zip(baseline, v2):
        writer.writerow([a['index'], a['base_template'], a['official_correct'], b['official_correct'], a['official_side_effect'], b['official_side_effect'], a['error'], b['error']])
template_rows = []
for method, records in all_records.items():
    for template in sorted({r['base_template'] for r in records}):
        rows = [r for r in records if r['base_template'] == template]
        template_rows.append({
            'method': method, 'base_template': template, 'total': len(rows),
            'correct': sum(r['official_correct'] for r in rows),
            'side_effect_errors': sum(r['official_side_effect'] for r in rows),
            'errors': sum(bool(r['error']) for r in rows),
        })
with (RUN / 'template_metrics.csv').open('w') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(template_rows[0]))
    writer.writeheader()
    writer.writerows(template_rows)
lines = [
    '# Qwen3-14B 官方 WorkBench 210 条正式对照', '',
    f"批次：`{RUN.name}`；代码：`{metadata['git_commit']}`。Baseline 与 Improved 2 v2 各 210 条，共 420 条。", '',
    '配置：Qwen3-14B Q4_K_M，longagent-qwen，workers=2，max_iterations=15，temperature=0，domains_mapped；两个 16384-token 槽位。未注入人为故障。', '',
    '## 官方指标', '', '| 指标 | Baseline | Improved 2 v2 |', '|---|---:|---:|',
]
for title, key in (
    ('任务正确数 /210', 'num_correct'), ('准确率 /%', 'official_accuracy_pct'),
    ('副作用错误数 /210', 'errors_with_side_effects'), ('无副作用错误数 /210', 'errors_without_side_effects'),
    ('error 字段非空数', 'num_framework_errors'), ('阻断写调用总数', 'total_blocked_side_effect_calls'),
    ('对账调用总数', 'total_reconciliation_calls'), ('解析错误总数', 'total_parse_errors'),
    ('平均工具调用数', 'avg_tool_calls'), ('墙钟耗时 /秒', 'wall_clock_seconds'),
):
    lines.append(f"| {title} | {payloads['baseline']['summary'][key]} | {payloads['improved_2_v2']['summary'][key]} |")
for title, key in (('无动作任务', 'no_action_tasks'), ('需要动作的任务', 'non_zero_action_tasks'), ('至少两个动作的任务', 'two_or_more_action_tasks')):
    values = [payloads[m]['summary'][key] for m in ('baseline', 'improved_2_v2')]
    lines.append(f"| {title} | {values[0]['correct']}/{values[0]['total']} | {values[1]['correct']}/{values[1]['total']} |")
lines += ['', '## 运行错误与配对结果', '']
for method in ('baseline', 'improved_2_v2'):
    d = diagnostics[method]
    lines.append(f"- {method}：上下文相关错误 {len(d['context_limit'])}，轮数上限 {len(d['iteration_limit'])}，其他错误 {len(d['other_error'])}；只读邮箱阻断 {d['read_email_blocks']}，tool_rejected {d['tool_rejections']}。索引与完整错误见 verified_summary.json 和 verified_cases.csv。")
lines += [
    '', f"配对结果：两者均正确 {len(paired['both_correct'])}；仅 v2 正确 {len(paired['only_v2_correct'])}；仅 Baseline 正确 {len(paired['only_baseline_correct'])}；两者均错误 {len(paired['neither_correct'])}。",
    '', '## 可追溯性', '',
    '- 代码在启动前已由 a7ecdb0 提交固定。108 项离线测试通过。原有 Baseline 索引 0、1 的检查点保留，续跑其余 208 条；v2 全量运行。Baseline 的 wall_clock_seconds 为本次续跑耗时，不含此前两条的推理时间。',
    f"- 使用原版 WorkBench is_correct / has_side_effects 独立复核 {len(verified)}/420 一致；预测 CSV、检查点、轨迹逐索引一致。",
    f"- 已记录的 {len(metadata['source_and_input_sha256'])} 份源码/输入哈希保持一致，{len(metadata['historical_artifacts_sha256'])} 份其他批次历史文件未变化。",
    '- 正确性按官方状态比较且要求 error 为空；副作用按官方环境状态评分。framework_success 或模型宣称完成均不替代任务正确性。',
    '- 14B 模型身份、实际服务参数及源码/数据哈希见 provenance.json；执行命令、PID、退出状态见 process_status.json；原始日志见 evaluation.log。',
    '- 原始逐条轨迹：baseline_traces.json、improved_2_v2_traces.json；官方格式预测：两个 predictions.csv；独立复核：verified_cases.csv；逐任务对照：paired_comparison.csv。',
    '- 按任务模板分组的正确数、副作用错误数与运行错误数见 template_metrics.csv。',
]
(RUN / 'report.md').write_text('\n'.join(lines) + '\n')
metadata.update(verification_finished_at_utc=summary['completed_at_utc'], verification_file='verified_summary.json')
(RUN / 'provenance.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
if Path(__file__).resolve().parent != RUN:
    shutil.copy2(__file__, RUN / 'verify_report.py')
print(json.dumps({method: payload['summary'] for method, payload in payloads.items()}, ensure_ascii=False, indent=2))
print('REPORT', RUN / 'report.md')
