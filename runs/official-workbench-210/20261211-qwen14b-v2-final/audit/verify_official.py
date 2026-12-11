from verify_common import *
from collections import defaultdict

status = load(RUN / 'audit/official_process_status.json')
assert status.get('state') == 'completed' and status['returncode'] == 0
meta = load(RUN / 'provenance.json')
gt_rows = tasks()
old = ROOT / 'runs/official-workbench-210/20261210-qwen14b-baseline-v2'
redirects = load(RUN / 'audit/official_artifact_redirects.json')
current_result = next(Path(row['actual']) for row in redirects if '/experiments/results/' in row['requested'])
datasets = (
    ('baseline_14b', old, ROOT / 'experiments/results/official_workbench_210_baseline_20261210-qwen14b-baseline-v2.json', 'baseline'),
    ('v2_a7ecdb0', old, ROOT / 'experiments/results/official_workbench_210_improved_2_v2_20261210-qwen14b-baseline-v2.json', 'improved_2_v2'),
    ('v2_3182779', RUN, current_result, 'improved_2_v2'),
)
all_records = {}
metrics = {}
all_verified = []
guard_events = []
all_guard_summaries = {}


def error_category(record):
    error = (record['error'] or '').lower()
    maximum_step = max((step.get('step', 0) for step in record['steps']), default=0)
    if not error:
        return ''
    if 'context' in error:
        return 'context_limit'
    if 'iteration limit or time limit' in error:
        if maximum_step >= 15:
            return 'iteration_limit'
        if record['elapsed_seconds'] >= 180:
            return 'execution_time_limit'
        return 'iteration_or_time_limit_ambiguous'
    if 'timeout' in error or 'timed out' in error:
        return 'request_timeout'
    if 'parse' in error or 'jsondecode' in error:
        return 'parse_exception'
    return 'other_error'


for label, folder, result_file, method in datasets:
    payload = load(result_file)
    assert payload['method'] == method and payload['model_id'] == 'longagent-qwen'
    assert payload['workers'] == 2 and payload['max_iterations'] == 15 and payload['temperature'] == 0
    assert payload['tool_selection'] == 'domains_mapped' and payload['limit'] is None
    assert payload['code_commit'].startswith('3182779' if label == 'v2_3182779' else 'a7ecdb0')
    records = load(folder / f'{method}_traces.json')
    checkpoints = [json.loads(line) for line in (folder / f'{method}_checkpoint.jsonl').read_text().splitlines() if line.strip()]
    assert len(checkpoints) == 210 and len({r['index'] for r in checkpoints}) == 210
    checkpoint_by_idx = {r['index']: r for r in checkpoints}
    assert len(records) == 210 and [r['index'] for r in records] == list(range(210))
    with (folder / f'{method}_predictions.csv').open() as stream:
        predictions = list(csv.DictReader(stream))
    assert len(predictions) == 210
    categories = defaultdict(list)
    guard_counts = Counter()
    guard_indices = defaultdict(set)
    for index, (record, prediction, gt_row) in enumerate(zip(records, predictions, gt_rows)):
        assert record['task'] == prediction['task'] == gt_row['task']
        assert record['base_template'] == gt_row['base_template']
        assert record['ground_truth_actions'] == ast.literal_eval(gt_row['outcome'])
        assert record['function_calls'] == ast.literal_eval(prediction['function_calls'])
        assert record['output'] == prediction['full_response'] and record['error'] == prediction['error']
        assert {key: value for key, value in record.items() if key not in ('official_correct', 'official_side_effect')} == checkpoint_by_idx[index]
        assert record.get('subgoal_state') is None
        correct, side = score(record, record['ground_truth_actions'])
        category = error_category(record)
        if category:
            categories[category].append(index)
        if record['parse_errors']:
            categories['tasks_with_parse_errors'].append(index)
        d = diagnostics(record)
        if method != 'baseline':
            blocked = sum(decision.get('allowed') is False for decision in record['monitor_decisions'])
            assert blocked == record['blocked_side_effect_calls']
            assert blocked == sum(d['write_blocks'].values()), (label, index, blocked, d)
        for step in record['steps']:
            reason = None
            event_type = 'block'
            if step['action'] == 'crm_pagination_gate_nudge':
                reason = 'crm_pagination_gate_nudge'
                event_type = 'read_verification_nudge'
            else:
                try:
                    observation = json.loads(step['observation'])
                except (TypeError, ValueError):
                    continue
                if isinstance(observation, dict):
                    if observation.get('code') == 'blocked':
                        reason = observation.get('reason', '')
                    elif observation.get('code') == 'reconciliation_not_allowed':
                        reason = 'reconciliation_not_allowed'
                        event_type = 'reconciliation_misuse'
                    elif observation.get('code') == 'tool_rejected':
                        reason = 'tool_rejected'
                        event_type = 'application_rejection'
            if reason is not None:
                guard_counts[reason] += 1
                guard_indices[reason].add(index)
                guard_events.append({'version': label, 'index': index, 'step': step.get('step'),
                                     'action': step['action'], 'event_type': event_type, 'reason': reason,
                                     'arguments': json.dumps(step['action_input'], ensure_ascii=False),
                                     'observation': step['observation']})
        all_verified.append({'version': label, 'index': index, 'official_correct': correct,
                             'official_side_effect': side, 'framework_success': record['framework_success'],
                             'ground_truth_actions': len(record['ground_truth_actions']),
                             'error_category': category, 'error': record['error'],
                             'parse_errors': record['parse_errors'], 'total_tool_calls': record['total_tool_calls'],
                             'blocked_write_calls': record['blocked_side_effect_calls'],
                             'reconciliation_calls': record['reconciliation_calls']})
        if (index + 1) % 50 == 0 or index == 209:
            print(f'Original official evaluator: {label} {index+1}/210', flush=True)
    computed = {
        'total_tasks': 210, 'num_correct': sum(r['official_correct'] for r in records),
        'errors_with_side_effects': sum(not r['official_correct'] and r['official_side_effect'] for r in records),
        'errors_without_side_effects': sum(not r['official_correct'] and not r['official_side_effect'] for r in records),
        'num_framework_errors': sum(bool(r['error']) for r in records),
        'total_parse_errors': sum(r['parse_errors'] for r in records),
    }
    assert all(payload['summary'][key] == value for key, value in computed.items())
    assert computed['num_correct'] + computed['errors_with_side_effects'] + computed['errors_without_side_effects'] == 210
    groups = {}
    for key, predicate, expected_total in (
        ('no_action_tasks', lambda r: not r['ground_truth_actions'], 41),
        ('non_zero_action_tasks', lambda r: bool(r['ground_truth_actions']), 169),
        ('two_or_more_action_tasks', lambda r: len(r['ground_truth_actions']) >= 2, 46),
    ):
        selected = [r for r in records if predicate(r)]
        assert len(selected) == expected_total
        groups[key] = {'correct': sum(r['official_correct'] for r in selected), 'total': len(selected)}
        assert payload['summary'][key]['correct'] == groups[key]['correct']
        assert payload['summary'][key]['total'] == groups[key]['total']
    metrics[label] = {**payload['summary'], 'groups': groups, 'error_categories': dict(categories)}
    all_guard_summaries[label] = {reason: {'calls': count, 'tasks': len(guard_indices[reason]), 'indices': sorted(guard_indices[reason])} for reason, count in sorted(guard_counts.items())}
    all_records[label] = records

paired = []
transitions = {}
for reference in ('baseline_14b', 'v2_a7ecdb0'):
    a = all_records[reference]
    b = all_records['v2_3182779']
    transitions[reference] = {
        'gained': [i for i in range(210) if not a[i]['official_correct'] and b[i]['official_correct']],
        'regressed': [i for i in range(210) if a[i]['official_correct'] and not b[i]['official_correct']],
        'both_correct': [i for i in range(210) if a[i]['official_correct'] and b[i]['official_correct']],
        'both_incorrect': [i for i in range(210) if not a[i]['official_correct'] and not b[i]['official_correct']],
    }
for i, row in enumerate(gt_rows):
    paired_row = {'index': i, 'base_template': row['base_template'], 'task': row['task'], 'ground_truth_actions': len(ast.literal_eval(row['outcome']))}
    for label in all_records:
        r = all_records[label][i]
        paired_row.update({f'{label}_correct': r['official_correct'], f'{label}_side_effect': r['official_side_effect'],
                           f'{label}_error': r['error'], f'{label}_error_category': error_category(r)})
    paired_row['change_vs_baseline'] = 'gained' if i in transitions['baseline_14b']['gained'] else 'regressed' if i in transitions['baseline_14b']['regressed'] else 'unchanged'
    paired_row['change_vs_previous_v2'] = 'gained' if i in transitions['v2_a7ecdb0']['gained'] else 'regressed' if i in transitions['v2_a7ecdb0']['regressed'] else 'unchanged'
    paired.append(paired_row)
templates = []
for number, template in enumerate(sorted({row['base_template'] for row in gt_rows}), 1):
    indices = [i for i, row in enumerate(gt_rows) if row['base_template'] == template]
    entry = {'template_id': f'T{number:02d}', 'base_template': template, 'total': len(indices), 'indices': json.dumps(indices)}
    for label, records in all_records.items():
        selected = [records[i] for i in indices]
        entry.update({f'{label}_correct': sum(r['official_correct'] for r in selected),
                      f'{label}_side_effect_errors': sum(r['official_side_effect'] and not r['official_correct'] for r in selected),
                      f'{label}_runtime_errors': sum(bool(r['error']) for r in selected)})
    for reference, suffix in (('baseline_14b', 'baseline'), ('v2_a7ecdb0', 'previous_v2')):
        gains = [i for i in indices if i in transitions[reference]['gained']]
        losses = [i for i in indices if i in transitions[reference]['regressed']]
        entry.update({f'gain_count_vs_{suffix}': len(gains), f'regression_count_vs_{suffix}': len(losses),
                      f'gained_indices_vs_{suffix}': json.dumps(gains), f'regressed_indices_vs_{suffix}': json.dumps(losses),
                      f'net_correct_vs_{suffix}': len(gains) - len(losses)})
    templates.append(entry)
write_csv(RUN / 'verified_cases.csv', all_verified)
write_csv(RUN / 'paired_comparison.csv', paired)
write_csv(RUN / 'template_metrics.csv', templates)
merged_date_corrections = {label: 0 for label in all_records}
for event in guard_events:
    if event['reason'] == 'missing_crm_status_filter':
        observation = json.loads(event['observation'])
        if observation.get('leaked_fields'):
            merged_date_corrections[event['version']] += 1
if guard_events:
    write_csv(RUN / 'guard_events.csv', guard_events)
integrity = verify_integrity(full_models=True)
service = service_check()
save(RUN / 'service_after.json', service)
summary = {'batch_id': RUN.name, 'code_commit': meta['git_commit'], 'methods': metrics,
           'paired_outcomes': transitions, 'guard_statistics': all_guard_summaries,
           'date_corrections_merged_into_missing_status_feedback': merged_date_corrections,
           'original_official_evaluator_verified_current': 210, 'original_official_evaluator_verified_with_comparators': 630,
           'prediction_trace_checkpoint_indices_consistent': True, 'integrity': integrity,
           'completed_at_utc': datetime.now(timezone.utc).isoformat(),
           'stopping_error_classification': 'AGENT_STOPPED_MESSAGE: max observed step>=15 -> iteration_limit; otherwise elapsed>=180 -> execution_time_limit; otherwise ambiguous. Raw errors retained.'}
save(RUN / 'verified_summary.json', summary)
meta = load(RUN / 'provenance.json')
meta.update(service_after=service, completed_at_utc=summary['completed_at_utc'], verification=summary,
            process_status=status, artifact_redirects=redirects)
save(RUN / 'provenance.json', meta)
lines = ['# Qwen3-14B 官方 WorkBench 210 条三方正式对照', '',
         f'本轮批次 `{RUN.name}`；代码 `{meta["git_commit"]}`。仅新运行 Improved 2 v2 的 210 条；复用并独立重新评分已有 14B Baseline 与 a7ecdb0 v2 归档，未重跑历史模型实验。', '',
         '配置：Qwen3-14B Q4_K_M、reasoning off、2 个 16384-token 槽位；longagent-qwen，domains_mapped，workers=2，max_iterations=15，temperature=0。日期前缀由原入口生成，无任务覆盖或运行时提示词改写。122/122 离线单测通过；源码、提示词、原版 Tool Schema 与模型文件未改动。', '',
         '| 指标 | 14B Baseline | v2 @ a7ecdb0 | v2 @ 3182779 |', '|---|---:|---:|---:|']
for title, key in (('官方正确 /210', 'num_correct'), ('官方正确率 /%', 'official_accuracy_pct'),
                   ('副作用错误 /210', 'errors_with_side_effects'), ('无副作用错误 /210', 'errors_without_side_effects'),
                   ('运行错误任务数', 'num_framework_errors'), ('解析错误总数', 'total_parse_errors'),
                   ('写调用拦截总数', 'total_blocked_side_effect_calls'), ('对账调用', 'total_reconciliation_calls'),
                   ('墙钟耗时 /秒', 'wall_clock_seconds')):
    lines.append('| ' + title + ' | ' + ' | '.join(str(metrics[name][key]) for name in metrics) + ' |')
for title, key in (('无动作任务', 'no_action_tasks'), ('需要动作任务', 'non_zero_action_tasks'), ('多动作任务', 'two_or_more_action_tasks')):
    values = [metrics[name]['groups'][key] for name in metrics]
    lines.append('| ' + title + ' | ' + ' | '.join(f"{v['correct']}/{v['total']}" for v in values) + ' |')
lines += ['', '## 运行错误分类', '', '| 分类 | Baseline | v2 @ a7ecdb0 | v2 @ 3182779 |', '|---|---:|---:|---:|']
for category in ('context_limit', 'iteration_limit', 'execution_time_limit', 'iteration_or_time_limit_ambiguous', 'request_timeout', 'parse_exception', 'other_error', 'tasks_with_parse_errors'):
    lines.append('| ' + category + ' | ' + ' | '.join(str(len(metrics[name]['error_categories'].get(category, []))) for name in metrics) + ' |')
lines += ['', '停止错误的原始字符串同时涵盖轮数与执行时间上限；这里用最大观测轮次和耗时区分可判定的情况，其余保留 ambiguous。逐例证据和原始错误均在 verified_cases.csv。', '', '## 逐任务提升与回归', '']
for reference in transitions:
    t = transitions[reference]
    lines.append(f"- 对比 {reference}：新增正确 {len(t['gained'])}，回归 {len(t['regressed'])}，均正确 {len(t['both_correct'])}，均错误 {len(t['both_incorrect'])}。新增索引 {t['gained']}；回归索引 {t['regressed']}。")
lines += ['', '## 按模板分组', '', '完整模板、分母、正确数、副作用错误、运行错误及提升/回归索引见 template_metrics.csv；T 编号对应其中 template_id。', '',
          '| 模板 | 总数 | Baseline 正确 | 旧 v2 正确 | 本轮正确 | 对旧版新增 | 对旧版回归 |', '|---|---:|---:|---:|---:|---:|---:|']
for row in templates:
    lines.append(f"| {row['template_id']} | {row['total']} | {row['baseline_14b_correct']} | {row['v2_a7ecdb0_correct']} | {row['v2_3182779_correct']} | {row['gain_count_vs_previous_v2']} | {row['regression_count_vs_previous_v2']} |")
lines += ['', '## 护栏实际触发', '', '下表为调用/提示事件数；guard_events.csv 提供版本、索引、轮次、工具、参数和原始反馈。触发任务数与索引见 verified_summary.json。', '',
          '| 事件 | Baseline | v2 @ a7ecdb0 | v2 @ 3182779 |', '|---|---:|---:|---:|']
required = {'ungrounded_read_email_argument', 'ungrounded_email_argument', 'missing_crm_status_filter', 'cross_domain_date_filter_leakage',
            'redundant_read_without_state_change', 'crm_pagination_gate_nudge', 'mutually_exclusive_branch_already_taken',
            'exclusive_branch_email_already_sent', 'customer_status_mismatch', 'reconciliation_not_allowed'}
reasons = required | {reason for d in all_guard_summaries.values() for reason in d}
for reason in sorted(reasons):
    lines.append('| ' + reason + ' | ' + ' | '.join(str(all_guard_summaries[name].get(reason, {}).get('calls', 0)) for name in metrics) + ' |')
lines += ['', '缺少 status 且同时存在 analytics 日期泄漏时，反馈优先使用 missing_crm_status_filter，并合并日期纠正提示；合并发生次数：' + '，'.join(f'{name}={merged_date_corrections[name]}' for name in metrics) + '。因此独立 cross_domain_date_filter_leakage 次数与全部日期纠正次数不完全相同。']
lines += ['', '## 可追溯性与边界', '',
          '- 新批次 210/210 使用 third_party/WorkBench 原版 is_correct / has_side_effects 独立复核；含历史三方共 630 条，预测 CSV、checkpoint 和 traces 按索引一致。官方正确要求最终状态匹配且 error 为空；框架正常结束不代表任务正确。',
          f"- {integrity['historical_artifacts_hash_verified']} 份本轮开始前已存在的历史归档、{integrity['third_party_files_hash_verified']} 份 third_party 文件以及全部记录的受跟踪文件哈希未变化。4B 与 14B 模型完整 SHA-256 前后相同。",
          '- 服务前后健康、PID 和参数保持一致，详见 service_before.json、service_after.json；模型哈希、命令、代码快照和输出路径重定向映射见 provenance.json 与 audit/。旧的按日期公共 manifest 未被写入。',
          '- 历史 Baseline 的墙钟耗时沿用原归档，为续跑 208 条的耗时，不含更早已完成的两条；本轮为完整 210 条耗时。',
          '- 本轮只生成评测归档，没有更新 README.md 或 EXPERIMENT_REPORT.md，也未开启 reasoning on。',
]
(RUN / 'report.md').write_text('\n'.join(lines) + '\n')
print(json.dumps({'metrics': metrics, 'paired_outcomes': transitions, 'integrity': integrity}, ensure_ascii=False, indent=2))
print('REPORT', RUN / 'report.md')
