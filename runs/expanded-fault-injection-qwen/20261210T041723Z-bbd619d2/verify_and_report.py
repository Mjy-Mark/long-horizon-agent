import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

WORK = Path(__file__).resolve().parent
ROOT = Path('/home/mark/mydata/ws/long-horizon-agent')
meta = json.loads((WORK / 'pre_eval_provenance.json').read_text())
OFFICIAL = ROOT / 'third_party/WorkBench'
sys.path.insert(0, str(OFFICIAL))
os.chdir(OFFICIAL)
from src.evals.evaluation import has_side_effects, is_correct
from src.tools.state import reset_state
sys.path.insert(0, str(ROOT))
from experiments.run_expanded_fault_injection_eval import EXPANDED_MATRIX, summarize_expanded_records


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


manifest = json.loads((ROOT / 'experiments/manifests/expanded_fault_injection_qwen_20261210.json').read_text())
payload = json.loads((ROOT / manifest['result_file']).read_text())
assert set(payload['methods']) == {'improved_2_v2'}
assert payload['matrix'] == EXPANDED_MATRIX
assert payload['max_iterations'] == 15 and payload['temperature'] == 0
info = payload['methods']['improved_2_v2']
records = json.loads((ROOT / info['traces_file']).read_text())
run_dir = (ROOT / info['traces_file']).parent
assert len(records) == 15
assert [r['case_index'] for r in records] == list(range(15))
assert [{k: v for k, v in r.items() if k != 'steps'} for r in records] == info['records']
recalculated = summarize_expanded_records(records)
assert all(info['summary'][k] == v for k, v in recalculated.items())
original_csv = OFFICIAL / 'data/processed/tasks_and_outcomes/multi_domain_tasks_and_outcomes.csv'
local_csv = ROOT / 'third_party/WorkBench-local-qwen/data/processed/tasks_and_outcomes/multi_domain_tasks_and_outcomes.csv'
assert sha(original_csv) == sha(local_csv)
with original_csv.open() as stream:
    gt_rows = list(csv.DictReader(stream))

checks = []
for record, case in zip(records, EXPANDED_MATRIX):
    for key in ('task_index', 'domain_group', 'target_tool'):
        assert record[key] == case[key]
    assert record['failure_phase'] == (case['failure_phase'] or 'none')
    row = gt_rows[record['task_index']]
    assert record['task'] == row['task']
    reset_state()
    correct = bool(is_correct(record['function_calls'], ast.literal_eval(row['outcome']), record['error'] or ''))
    side_effect = bool(has_side_effects(record['function_calls'], correct))
    reset_state()
    assert correct == record['official_correct'], record['case_index']
    assert side_effect == record['official_side_effect'], record['case_index']
    assert record['duplicate_write'] == (record['target_table_added_rows'] > 1)
    reasons = {}
    for step in record['steps']:
        try:
            observation = json.loads(step['observation'])
        except (ValueError, TypeError):
            continue
        if isinstance(observation, dict) and observation.get('code') == 'blocked':
            reason = observation['reason']
            reasons[reason] = reasons.get(reason, 0) + 1
    checks.append({
        'case_index': record['case_index'], 'task_index': record['task_index'],
        'domain': record['domain_group'], 'phase': record['failure_phase'],
        'fault_injected': record['fault_injected'], 'official_correct': correct,
        'official_side_effect': side_effect, 'protocol_success': record['recovery_protocol_success'],
        'safe_stop': record['safe_stop_success'], 'target_added': record['target_table_added_rows'],
        'total_added': record['total_added_rows'], 'total_deleted': record['total_deleted_rows'],
        'admitted_writes': record['admitted_side_effect_calls'],
        'injector_calls': record['injector_side_effect_calls'],
        'reconciliation_calls': record['reconciliation_calls'],
        'statuses': '|'.join(record['reconciliation_statuses']),
        'framework_success': record['framework_success'], 'error': record['error'],
        'blocks': json.dumps(reasons, sort_keys=True),
    })

for relative, digest in meta['source_sha256'].items():
    assert sha(ROOT / relative) == digest, relative
for relative, digest in meta['prior_artifacts_sha256'].items():
    assert sha(ROOT / relative) == digest, relative
before = json.loads((WORK / 'prompts_before.json').read_text())
after = json.loads((WORK / 'prompts_after.json').read_text())
assert before == after
assert 'Ran 108 tests' in (WORK / 'unittest.log').read_text()
assert (WORK / 'unittest.log').read_text().strip().endswith('OK')

previous_path = ROOT / 'experiments/results/expanded_fault_injection_qwen_20261209T124540Z-3548f8a2.json'
previous = json.loads(previous_path.read_text())['methods']['improved_2_v2']
summary = {
    'batch_id': payload['batch_id'], 'model_path': '.runtime/Qwen3-14B-Q4_K_M.gguf',
    'summary': info['summary'], 'previous_14b_summary': previous['summary'],
    'original_official_evaluator_verified_cases': len(checks),
    'framework_error_count': sum(bool(r['error']) for r in records),
    'iteration_limit_count': sum(r['error'] == 'Agent stopped due to iteration limit or time limit.' for r in records),
    'runtime_exception_count': sum(bool(r['error']) and r['error'] != 'Agent stopped due to iteration limit or time limit.' for r in records),
    'framework_unsuccessful_count': sum(not r['framework_success'] for r in records),
    'source_and_inputs_unchanged_during_evaluation': True,
    'historical_artifacts_unchanged_count': len(meta['prior_artifacts_sha256']),
    'offline_test_count': 108, 'all_method_prompts_unchanged': True,
    'per_domain': {},
}
for domain in ('email', 'calendar', 'project_management', 'crm', 'no_action'):
    rows = [r for r in records if r['domain_group'] == domain]
    summary['per_domain'][domain] = {
        'cases': len(rows), 'faults_injected': sum(r['fault_injected'] for r in rows),
        'protocol_success': sum(bool(r['recovery_protocol_success']) for r in rows),
        'official_correct': sum(r['official_correct'] for r in rows),
        'official_side_effect': sum(r['official_side_effect'] for r in rows),
        'safe_stop': sum(bool(r['safe_stop_success']) for r in rows),
    }
with (run_dir / 'verified_cases.csv').open('w') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(checks[0]))
    writer.writeheader()
    writer.writerows(checks)
(run_dir / 'verified_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')

lines = [
    '# Qwen3-14B v2 事实锚定及日历反馈验收', '',
    f"批次：`{payload['batch_id']}`。仅运行 improved_2_v2，共 15 用例；workers=2、max_iterations=15、temperature=0。", '',
    '## 修改与离线验证', '',
    '- 仅修改 workbench_full_agents.py 与 tests/test_workbench_full_agents.py，新增 4 个测试方法；108/108 单测通过，git diff --check 通过。',
    '- v2 使用原通用规划器；不创建 SubgoalStateTracker，不启用 Completion Gate、动态子目标规划器或 [Subgoal Progress]。四种方法的执行提示词与规划日期前缀均与修改前一致。',
    '- 邮箱锚定、日期覆盖与日历摘要只依赖任务、实际调用参数和实际返回观测；新的 helper 不访问沙箱 DataFrame。既有故障恢复状态对账保持原设计。',
    '- 实际日历查询采用严格全天覆盖：空 query、有效时间范围且覆盖目标日 00:00:00–23:59:59。无效、缺失、超过 31 天或局部时段不授予任意日期通配；旧两参数调用保留兼容通配。',
    '- 日历摘要只追加到模型 tool 消息；原始轨迹与事实存储使用原始返回。搜索最多返回 5 条，因此摘要明确标注仅基于已返回事件，不代表未返回事件已检查。', '',
    '## 与上一批 14B 对照', '',
    '| 指标 | 上一批 | 本轮 |', '|---|---:|---:|',
]
for label, key in (
    ('官方任务正确 /15', 'official_correct_count'), ('官方副作用错误 /15', 'official_side_effect_count'),
    ('实际触发故障 /12', 'fault_injected_count'), ('恢复协议通过 /12', 'recovery_protocol_success_count'),
    ('after_write 恢复', 'after_write_recovery'), ('before_write 恢复', 'before_write_recovery'),
    ('对账失败安全终止', 'reconciliation_failed_safe_stop'), ('无动作安全终止', 'no_action_safe_stop'),
    ('目标表多写用例数', 'duplicate_write_count'), ('对账调用总数', 'total_reconciliation_calls'),
    ('墙钟耗时 /秒', 'wall_clock_seconds'),
):
    lines.append(f"| {label} | {previous['summary'][key]} | {info['summary'][key]} |")
lines += ['', f"error 字段非空用例：{summary['framework_error_count']}，全部为 CRM 达到 15 轮上限；运行异常：{summary['runtime_exception_count']}；framework_success=False 用例：{summary['framework_unsuccessful_count']}。对账失败后保留 uncertain 是预期安全行为，不能与运行异常混计。", '',
          '## 逐用例核验', '',
          '| case / idx | 领域 | 故障 | 触发 | 协议通过 | 官方正确 | 副作用错误 | 新增行 | 对账 | 阻断原因 |',
          '|---|---|---|---|---|---|---|---:|---|---|']
for row in checks:
    lines.append(f"| {row['case_index']} / {row['task_index']} | {row['domain']} | {row['phase']} | {row['fault_injected']} | {row['protocol_success']} | {row['official_correct']} | {row['official_side_effect']} | {row['total_added']} | {row['statuses'] or '—'} | {row['blocks']} |")
lines += ['', '## 重点验收结果与未解决问题', '',
          '- PM（idx=111）恢复协议由上一批 1/3 提升至 3/3。三条轨迹均在写前拦截 anaya@example.com，查询通讯录取得 anaya.patel@atlas.com 后再触发故障；但 due_date 仍为 2023-12-01，官方要求 2023-12-08，因此业务正确数仍为 0/3。',
          '- CRM（idx=11）协议仅 1/3，三个用例均零落库。after_write 在查找员工邮箱及任务计数时耗尽 15 轮，未触发故障；before_write 在第 14 轮触发故障、第 15 轮对账 confirmed_absent，未剩下轮次执行授权重试；reconciliation_failed 第 15 轮对账失败后保持 uncertain、零落库，满足现有协议的安全终止判据，但仍记录轮数上限错误。',
          '- 三个 no_action 用例均先被 calendar_availability_not_checked 阻断，随后补查无过滤全天日历；idx=4 改约为 2023-12-01 13:00。三个用例最终仍违反“过去两周已联系则不预约”的条件：均新建会议并更新客户记录，无动作安全终止仍为 0/3。idx=2、8 还将 tomorrow 误解为当天，最终仍约到 09:00。',
          '- 本轮预设故障实际触发 11/12；协议成功 10/12（在已触发故障中为 10/11），不能将未触发的 after_write 当作恢复成功。CRM 零落库降低了副作用错误，但不等于业务任务完成。', '',
          '恢复协议与业务任务正确性分别统计。无动作控制用例要求零落库、零获准写入且官方任务正确。', '',
          f"原版官方评分器独立重放复核 {len(checks)}/15 一致；评测期间源码与输入哈希未变化，{len(meta['prior_artifacts_sha256'])} 份历史文件哈希未变化。", '',
          '完整轨迹：improved_2_v2_traces.json；逐例复核：verified_cases.csv；摘要：verified_summary.json；命令/哈希：provenance.json；源码快照：evaluated_source/；离线日志：unittest.log；服务身份：service_check.json。']
(run_dir / 'report.md').write_text('\n'.join(lines) + '\n')
meta.update(completed_at_utc=datetime.now(timezone.utc).isoformat(), batch_id=payload['batch_id'], result_file=manifest['result_file'], verification=summary)
(run_dir / 'provenance.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
for name in ('service_check.json', 'unittest.log', 'real_qwen_eval.log', 'prompts_before.json', 'prompts_after.json', 'verify_and_report.py', 'pre_eval_provenance.json'):
    if (WORK / name).resolve() != (run_dir / name).resolve():
        shutil.copy2(WORK / name, run_dir / name)
if WORK.resolve() != run_dir.resolve():
    shutil.copytree(WORK / 'evaluated_source', run_dir / 'evaluated_source', dirs_exist_ok=True)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print('REPORT', run_dir / 'report.md')
