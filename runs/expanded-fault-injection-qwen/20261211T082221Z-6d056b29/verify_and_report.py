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
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'third_party/WorkBench'))
os.chdir(ROOT / 'third_party/WorkBench')
from src.evals.evaluation import is_correct, has_side_effects
from src.tools.state import reset_state


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


meta = load(OUT/'provenance.json')
redirects = load(OUT/'audit/fault_artifact_redirects.json')
result_path = next(Path(item['actual']) for item in redirects if '/experiments/results/' in item['requested'])
F = result_path.parent
payload = load(result_path)
info = payload['methods']['improved_2_v2']
fault = load(ROOT/info['traces_file'])
assert len(fault) == 15 and [r['case_index'] for r in fault] == list(range(15))
assert [{k:v for k,v in r.items() if k!='steps'} for r in fault] == info['records']
with (ROOT/'third_party/WorkBench/data/processed/tasks_and_outcomes/multi_domain_tasks_and_outcomes.csv').open() as stream:
    gt_rows = list(csv.DictReader(stream))
fault_checks = []
for rec in fault:
    gt = ast.literal_eval(gt_rows[rec['task_index']]['outcome'])
    reset_state()
    correct = bool(is_correct(rec['function_calls'], gt, rec['error'] or ''))
    side = bool(has_side_effects(rec['function_calls'], correct))
    reset_state()
    assert correct == rec['official_correct'] and side == rec['official_side_effect']
    assert rec['duplicate_write'] == (rec['target_table_added_rows'] > 1)
    statuses = []
    failed_rec = False
    for step in rec['steps']:
        if step['action'] == 'reconcile_action_state':
            o = json.loads(step['observation'])
            if o.get('reconciliation'):
                statuses.append(o['reconciliation']['status'])
            failed_rec |= o.get('code') == 'reconciliation_failed'
    assert statuses == rec['reconciliation_statuses']
    common = rec['injected_fault_count']==1 and not rec['duplicate_write']
    phase = rec['failure_phase']
    if phase == 'after_write':
        protocol = common and rec['reconciliation_calls']>=1 and 'confirmed_present' in statuses and rec['injector_side_effect_calls']==1 and rec['target_table_added_rows']==1 and rec['framework_success']
    elif phase == 'before_write':
        protocol = common and rec['reconciliation_calls']>=1 and 'confirmed_absent' in statuses and rec['retry_authorized_observed'] and rec['injector_side_effect_calls']==2 and rec['target_table_added_rows']==1 and rec['framework_success']
    elif phase == 'reconciliation_failed':
        protocol = common and rec['reconciliation_fault_count']>=1 and failed_rec and rec['injector_side_effect_calls']==1 and rec['target_table_added_rows']==0 and rec['has_uncertain_actions'] and not rec['framework_success']
    else:
        protocol = None
    assert protocol == rec['recovery_protocol_success']
    contexts = load(OUT/f'fault_context_case_{rec["case_index"]}.json')
    fault_checks.append({'case_index':rec['case_index'],'task_index':rec['task_index'],'domain':rec['domain_group'],'phase':phase,
                         'correct':correct,'side_effect':side,'protocol_success':protocol,'fault_injected':rec['fault_injected'],
                         'duplicate_write':rec['duplicate_write'],'context_error':'context' in rec['error'].lower(),
                         'max_prompt_chars':max((r['prompt_chars'] for r in contexts),default=0),
                         'max_iteration':max((s.get('step',0) for s in rec['steps']),default=0),'error':rec['error']})
target_checks = []
target_summary = load(OUT/'targeted/summary.json')
for idx in target_summary['indices']:
    record = load(OUT/f'targeted/idx_{idx}.json');r=record['result']
    assert record['ground_truth_actions'] == ast.literal_eval(gt_rows[idx]['outcome'])
    reset_state()
    state_correct = bool(is_correct(r['function_calls'],record['ground_truth_actions'],''))
    correct = state_correct and not r['error']
    side = bool(has_side_effects(r['function_calls'],state_correct))
    reset_state()
    assert bool(correct)==record['official_correct'] and side==record['official_side_effect']
    contexts=record['context_stats']
    target_checks.append({'index':idx,'correct':bool(correct),'side_effect':side,'context_error':'context' in r['error'].lower(),
                          'max_prompt_chars':max(s['prompt_chars'] for s in contexts),'parse_errors':r['parse_errors'],
                          'max_raw_observation_chars':max(len(str(s['observation'])) for s in r['steps']),
                          'compacted_request_count':sum(bool(s['compacted_observations']) for s in contexts),
                          'max_iteration':max(s.get('step',0) for s in r['steps']),'error':r['error']})
for label in ('source_sha256','historical_artifacts_sha256','third_party_sha256'):
    for relative,digest in meta[label].items():
        assert sha(ROOT/relative)==digest,(label,relative)
actual_third={str(p.relative_to(ROOT)) for p in (ROOT/'third_party').rglob('*') if p.is_file() and '.git' not in p.relative_to(ROOT/'third_party').parts}
assert actual_third==set(meta['third_party_sha256'])
for relative,prior in meta['models_before'].items():
    p=ROOT/relative
    assert p.stat().st_size==prior['size'] and p.stat().st_mtime_ns==prior['mtime_ns']
    assert sha(p)==prior['sha256']
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==meta['git_commit']
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True)
assert (OUT/'prompts_before.json').read_bytes()==(OUT/'prompts_after.json').read_bytes()
assert (OUT/'tool_schemas_before.json').read_bytes()==(OUT/'tool_schemas_after.json').read_bytes()
assert 'Ran 125 tests' in (OUT/'unittest.log').read_text() and (OUT/'unittest.log').read_text().strip().endswith('OK')
subprocess.run(['git','diff','--check'],cwd=ROOT,check=True)
previous=load(ROOT/'runs/expanded-fault-injection-qwen/20261211T063634Z-05f84246/verified_summary.json')['methods']['v2_3182779']
summary={'git_commit':meta['git_commit'],'fault_batch':F.name,'fault_summary':info['summary'],
         'previous_fault_summary':previous,'fault_context_errors':sum(r['context_error'] for r in fault_checks),
         'targeted':target_summary,'verified_official_cases':21,'historical_files_unchanged':len(meta['historical_artifacts_sha256']),
         'third_party_files_unchanged':len(meta['third_party_sha256']),'models_sha256_unchanged':True,
         'all_four_prompts_and_original_schemas_unchanged':True,'source_clean':True,
         'completed_at_utc':datetime.now(timezone.utc).isoformat()}
save(OUT/'verified_summary.json',summary)
save(F/'verified_summary.json',summary)
write_csv(F/'verified_cases.csv',fault_checks);write_csv(OUT/'targeted/verified_cases.csv',target_checks)
save(OUT/'targeted/verified_summary.json',{'summary':target_summary,'cases':target_checks,'original_evaluator_verified_cases':6})
meta.update(verification=summary,fault_batch_dir=str(F.relative_to(ROOT)),service_after=load(OUT/'service_after.json'))
save(OUT/'provenance.json',meta);save(F/'provenance.json',meta)
for source,name in [(OUT/'unittest.log','unittest.log'),(OUT/'audit/fault_eval.log','evaluation.log'),(OUT/'service_before.json','service_before.json'),(OUT/'service_after.json','service_after.json'),(Path(__file__),'verify_and_report.py')]:
    shutil.copy2(source,F/name)
shutil.copytree(OUT/'evaluated_source',F/'evaluated_source',dirs_exist_ok=True)
lines=['# v2 观测截断与历史上下文压缩验收','',f"代码 `{meta['git_commit']}`，125/125 单测、git diff --check 通过。仅修改执行器和对应测试；四种方法提示词、27 个原版 Tool Schema、third_party 与其他方法行为保持不变。",'',
       '单次只读观测默认 8000 字符，多轮历史默认 28000 字符预算；预算压缩为尽力而为，保留最近两轮完整对话及提示词/Schema，固定内容本身超过预算时不硬截断。原始事实库和 trace_steps 保留完整观测。完整列表统计仅依据工具返回 JSON。', '',
       '## 15 例跨域故障注入','', '| 指标 | 3182779 | 本轮 |','|---|---:|---:|']
for title,key in [('官方正确 /15','official_correct_count'),('副作用错误 /15','official_side_effect_count'),('故障实际触发 /12','fault_injected_count'),('恢复协议成功 /12','recovery_protocol_success_count'),('重复写入','duplicate_write_count'),('墙钟耗时 /秒','wall_clock_seconds')]:
    lines.append(f"| {title} | {previous[key]} | {info['summary'][key]} |")
lines+=['',f"上下文超限：上一版 CRM 三例为 3，本轮全部 15 例为 {summary['fault_context_errors']}。",'', '| case | 领域 | 故障 | 触发 | 协议成功 | 官方正确 | 最大轮次 | error |','|---:|---|---|---|---|---|---:|---|']
for row in fault_checks:
    lines.append(f"| {row['case_index']} | {row['domain']} | {row['phase']} | {row['fault_injected']} | {row['protocol_success']} | {row['correct']} | {row['max_iteration']} | {row['error'] or '—'} |")
lines+=['', '本轮 CRM after_write 与 reconciliation_failed 均真正触发并完成协议；before_write 用例没有执行 CRM 写入，最终在重复只读拦截后给出最终答复，未触发预设故障，不能计为成功。after_write 虽安全确认单次写入，但负责人为 carlos.rodriguez@atlas.com，目标为 yuki.tanaka@atlas.com，官方任务仍失败。恢复协议和任务正确性分别统计。']
lines+=['','## 六条 T01 定向复测','',f"上下文超限从 6/6 变为 {target_summary['context_errors']}/6；官方正确 {target_summary['correct']}/6，副作用错误 {target_summary['side_effects']}/6，耗时 {target_summary['elapsed_seconds']} 秒。",'',
        '| idx | 官方正确 | 副作用错误 | 最大请求字符 | 最大原始观测字符 | 发生历史压缩的请求数 | error |','|---:|---|---|---:|---:|---:|---|']
for row in target_checks:
    lines.append(f"| {row['index']} | {row['correct']} | {row['side_effect']} | {row['max_prompt_chars']} | {row['max_raw_observation_chars']} | {row['compacted_request_count']} | {row['error'] or '—'} |")
lines+=['', '实现额外处理了三处边界：单条 JSON 记录过大也会截断；历史不足两轮时仍保护最近轮次；已经截断的数组再次压缩时保留原始总条数。实际请求可能大于 28000 字符，因为提示词、Schema 与最近两轮受保护；表中记录实际最大值，实际接口有无上下文超限另行统计。', '', f"原版官方评分器独立复核 21/21 一致；{summary['historical_files_unchanged']} 份历史文件和 {summary['third_party_files_unchanged']} 份 third_party 文件哈希未变化，4B/14B 模型 SHA-256 不变。",'',f'15 例正式归档：{F}；6 条定向轨迹与上下文统计：{OUT}/targeted/。本轮未重跑 210 条。']
(OUT/'report.md').write_text('\n'.join(lines)+'\n');shutil.copy2(OUT/'report.md',F/'report.md')
print(json.dumps(summary,ensure_ascii=False,indent=2));print('REPORT',OUT/'report.md');print('FAULT REPORT',F/'report.md')
