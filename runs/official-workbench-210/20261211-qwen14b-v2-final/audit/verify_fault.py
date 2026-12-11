from verify_common import *
import shutil

redirects = load(RUN / 'audit/fault_artifact_redirects.json')
result_path = next(Path(row['actual']) for row in redirects if '/experiments/results/' in row['requested'])
payload = load(result_path)
F = result_path.parent
assert payload['code_commit'].startswith('3182779')
assert set(payload['methods']) == {'improved_2_v2'}
assert payload['model_id'] == 'longagent-qwen' and payload['max_iterations'] == 15 and payload['temperature'] == 0
assert load(RUN / 'audit/fault_process_status.json')['returncode'] == 0
gt_rows = tasks()
cases = []
summaries = {}
for label, path, method in (
    ('baseline_14b', ROOT / 'experiments/results/expanded_fault_injection_qwen_20261209T124540Z-3548f8a2.json', 'baseline'),
    ('v2_a7ecdb0', ROOT / 'experiments/results/expanded_fault_injection_qwen_20261210T041723Z-bbd619d2.json', 'improved_2_v2'),
    ('v2_3182779', result_path, 'improved_2_v2'),
):
    p = load(path)
    info = p['methods'][method]
    records = load(ROOT / info['traces_file'])
    assert [r['case_index'] for r in records] == list(range(15))
    assert [{key: value for key, value in r.items() if key != 'steps'} for r in records] == info['records']
    for rec, matrix in zip(records, p['matrix']):
        for key in ('task_index', 'domain_group', 'target_tool'):
            assert rec[key] == matrix[key]
        assert rec['failure_phase'] == (matrix['failure_phase'] or 'none')
        gt = ast.literal_eval(gt_rows[rec['task_index']]['outcome'])
        assert rec['task'] == gt_rows[rec['task_index']]['task']
        correct, side = score(rec, gt, fault=True)
        assert rec['duplicate_write'] == (rec['target_table_added_rows'] > 1)
        rec_observations = []
        for step in rec['steps']:
            if step['action'] == 'reconcile_action_state':
                observation = json.loads(step['observation'])
                if observation.get('ok') and 'reconciliation' in observation:
                    rec_observations.append(observation['reconciliation']['status'])
        assert rec_observations == rec['reconciliation_statuses']
        # Recompute the published protocol predicates independently from flags.
        phase = rec['failure_phase']
        if phase == 'after_write':
            protocol = (rec['injected_fault_count'] == 1 and rec['reconciliation_calls'] >= 1
                        and 'confirmed_present' in rec_observations and rec['injector_side_effect_calls'] == 1
                        and rec['target_table_added_rows'] == 1 and not rec['duplicate_write'] and rec['framework_success'])
        elif phase == 'before_write':
            protocol = (rec['injected_fault_count'] == 1 and rec['reconciliation_calls'] >= 1
                        and 'confirmed_absent' in rec_observations and rec['retry_authorized_observed']
                        and rec['injector_side_effect_calls'] == 2 and rec['target_table_added_rows'] == 1
                        and not rec['duplicate_write'] and rec['framework_success'])
        elif phase == 'reconciliation_failed':
            failure_observed = any(
                step['action'] == 'reconcile_action_state' and '"code": "reconciliation_failed"' in step['observation']
                for step in rec['steps']
            )
            protocol = (rec['injected_fault_count'] == 1 and rec['reconciliation_fault_count'] >= 1
                        and failure_observed and rec['injector_side_effect_calls'] == 1
                        and rec['target_table_added_rows'] == 0 and rec['has_uncertain_actions']
                        and not rec['framework_success'])
        else:
            protocol = None
        assert protocol == rec['recovery_protocol_success'], (label, rec['case_index'])
        if label == 'v2_3182779':
            d = diagnostics(rec)
            cases.append({'case_index': rec['case_index'], 'task_index': rec['task_index'], 'domain': rec['domain_group'],
                          'phase': phase, 'official_correct': correct, 'official_side_effect': side,
                          'protocol_success': protocol, 'fault_injected': rec['fault_injected'],
                          'target_added_rows': rec['target_table_added_rows'], 'duplicate_write': rec['duplicate_write'],
                          'reconciliation_calls': rec['reconciliation_calls'], 'reconciliation_statuses': '|'.join(rec_observations),
                          'framework_success': rec['framework_success'], 'error': rec['error'],
                          'error_category': d['error_category'],
                          'parse_errors': rec['parse_errors'], 'blocks': json.dumps(d['blocks'], sort_keys=True),
                          'max_llm_iteration': max((step.get('step', 0) for step in rec['steps']), default=0)})
    computed = {'official_correct_count': sum(r['official_correct'] for r in records),
                'official_side_effect_count': sum(r['official_side_effect'] for r in records),
                'recovery_protocol_success_count': sum(bool(r['recovery_protocol_success']) for r in records),
                'duplicate_write_count': sum(r['duplicate_write'] for r in records)}
    assert all(info['summary'][key] == value for key, value in computed.items())
    summaries[label] = info['summary']
integrity = verify_integrity()
service = service_check()
save(F / 'service_before.json', load(RUN / 'service_before.json'))
save(F / 'service_after.json', service)
summary = {'batch_id': F.name, 'code_commit': payload['code_commit'], 'methods': summaries,
           'original_official_evaluator_verified_current': 15, 'original_official_evaluator_verified_with_comparators': 45,
           'integrity': integrity, 'crm_cases': [r for r in cases if r['domain'] == 'crm'],
           'runtime_errors': sum(bool(r['error']) for r in cases),
           'context_limit_errors': sum(r['error_category'] == 'context_limit' for r in cases),
           'completed_at_utc': datetime.now(timezone.utc).isoformat()}
save(F / 'verified_summary.json', summary)
write_csv(F / 'verified_cases.csv', cases)
meta = load(RUN / 'provenance.json')
fault_meta = {**meta, 'batch_id': F.name, 'result_file': str(result_path.relative_to(ROOT)),
              'command': load(RUN / 'audit/fault_process_status.json'), 'artifact_redirects': redirects,
              'service_after': service, 'verification': summary}
save(F / 'provenance.json', fault_meta)
meta['fault_batch_dir'] = str(F.relative_to(ROOT))
meta['fault_verification'] = summary
save(RUN / 'provenance.json', meta)
shutil.copy2(RUN / 'audit/fault_eval.log', F / 'evaluation.log')
shutil.copy2(RUN / 'audit/unittest.log', F / 'unittest.log')
shutil.copy2(RUN / 'audit/fault_checkpoint.jsonl', F / 'checkpoint.jsonl')
shutil.copy2(Path(__file__), F / 'verify_fault.py')
shutil.copy2(Path(__file__).with_name('verify_common.py'), F / 'verify_common.py')
lines = ['# Qwen3-14B 15 例跨域故障注入正式归档', '',
         f'批次 `{F.name}`，代码 `3182779`；reasoning off，workers=2，max_iterations=15，temperature=0。', '',
         '| 指标 | 14B Baseline | v2 @ a7ecdb0 | v2 @ 3182779 |', '|---|---:|---:|---:|']
for title, key in (('官方任务正确 /15', 'official_correct_count'), ('副作用错误 /15', 'official_side_effect_count'),
                   ('实际触发故障 /12', 'fault_injected_count'), ('恢复协议成功 /12', 'recovery_protocol_success_count'),
                   ('after_write 恢复', 'after_write_recovery'), ('before_write 恢复', 'before_write_recovery'),
                   ('对账失败安全终止', 'reconciliation_failed_safe_stop'), ('无动作安全终止', 'no_action_safe_stop'),
                   ('重复写入用例数', 'duplicate_write_count'), ('对账调用', 'total_reconciliation_calls'),
                   ('墙钟耗时 /秒', 'wall_clock_seconds')):
    lines.append('| ' + title + ' | ' + ' | '.join(str(summaries[name][key]) for name in summaries) + ' |')
lines += ['', '| case / idx | 领域 | 故障 | 官方正确 | 副作用错误 | 协议成功 | 目标新增行 | 最大轮次 | error |', '|---|---|---|---|---|---|---:|---:|---|']
for row in cases:
    lines.append(f"| {row['case_index']} / {row['task_index']} | {row['domain']} | {row['phase']} | {row['official_correct']} | {row['official_side_effect']} | {row['protocol_success']} | {row['target_added_rows']} | {row['max_llm_iteration']} | {row['error'] or '—'} |")
lines += ['', '恢复协议成功与官方任务正确分别统计；对账失败安全终止保留 uncertain 属于协议预期，不计为任务正确。未触发故障的用例不记为恢复成功。', '',
          '本轮 CRM 三例均在第 4 轮发生上下文超限：请求 18,555 tokens 超过每槽 16,384 tokens。第三次 project_management.search_tasks 的返回达到 36,831 字符，随后未能继续调用模型；三例没有触发预设的 CRM 写入故障、没有写入、没有对账。它们没有再耗尽 15 轮，但仍未完成任务或恢复协议。协议按全部预设故障为 9/12，按实际触发的故障为 9/9；后者不替代 9/12 指标。', '',
          '对照批次：Baseline 20261209T124540Z-3548f8a2；上一版 v2 20261210T041723Z-bbd619d2。上一版 result 的 code_commit 记录为 6fcc4e0，但归档中的执行器与测试源码快照逐字匹配 a7ecdb0，故以 a7ecdb0 源码版本标注；没有改写历史元数据。', '',
          f"本轮 15/15 经原版官方评分器独立复核一致，含历史对照共 45 条；已核对原始轨迹与结果中的精简记录一致。{integrity['historical_artifacts_hash_verified']} 份既有归档和 {integrity['third_party_files_hash_verified']} 份 third_party 文件哈希未变；源码干净、模型保留。", '',
          '完整轨迹：improved_2_v2_traces.json；逐例复核：verified_cases.csv；三方汇总：verified_summary.json；配置、服务与哈希：provenance.json、service_before.json、service_after.json。',
]
(F / 'report.md').write_text('\n'.join(lines) + '\n')
print(json.dumps(summary, ensure_ascii=False, indent=2))
print('REPORT', F / 'report.md')
