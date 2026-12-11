"""Read-only source/history checks and original WorkBench scoring helpers."""
import ast
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path('/home/mark/mydata/ws/long-horizon-agent')
RUN = ROOT / 'runs/official-workbench-210/20261211-qwen14b-v2-final'
OFFICIAL = ROOT / 'third_party/WorkBench'
sys.path.insert(0, str(OFFICIAL))
os.chdir(OFFICIAL)
from src.evals.evaluation import is_correct, has_side_effects
from src.evals.actions import execute_actions_and_reset_state
from src.tools.state import reset_state, get_state


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_csv(path, rows):
    with Path(path).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tasks():
    relative = 'data/processed/tasks_and_outcomes/multi_domain_tasks_and_outcomes.csv'
    assert sha(OFFICIAL / relative) == sha(ROOT / 'third_party/WorkBench-local-qwen' / relative)
    with (OFFICIAL / relative).open() as stream:
        result = list(csv.DictReader(stream))
    assert len(result) == 210
    return result


def score(record, gt, fault=False):
    reset_state()
    error = record['error'] or ''
    state_correct = bool(is_correct(record['function_calls'], gt, ''))
    correct = bool(is_correct(record['function_calls'], gt, error)) if fault else state_correct and not error
    # Fault runner intentionally passes task correctness (including error) here.
    side = bool(has_side_effects(record['function_calls'], correct if fault else state_correct))
    reset_state()
    assert bool(correct) == record['official_correct']
    assert side == record['official_side_effect']
    return bool(correct), side


def service_check():
    meta = load(RUN / 'provenance.json')
    pid = meta['service_before']['pid']
    result = {'pid': pid}
    for route in ('health', 'v1/models'):
        with urllib.request.urlopen('http://127.0.0.1:8080/' + route, timeout=10) as response:
            result[route] = json.load(response)
    result['process'] = subprocess.check_output(['ps', '-p', str(pid), '-o', 'pid=,args='], text=True).strip()
    result['gpu_memory'] = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,memory.free', '--format=csv,noheader'], text=True).strip()
    result['recorded_at_utc'] = datetime.now(timezone.utc).isoformat()
    assert result['health'] == {'status': 'ok'}
    assert result['process'] == meta['service_before']['process']
    return result


def verify_integrity(full_models=False):
    meta = load(RUN / 'provenance.json')
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == meta['git_commit']
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True)
    for label in ('tracked_source_sha256', 'historical_artifacts_sha256', 'third_party_sha256'):
        for relative, digest in meta[label].items():
            assert sha(ROOT / relative) == digest, (label, relative)
    for relative, digest in meta.get('fault_archive_sha256', {}).items():
        assert sha(ROOT / relative) == digest, ('completed_fault_archive', relative)
    actual = {
        str(path.relative_to(ROOT)) for path in (ROOT / 'third_party').rglob('*')
        if path.is_file() and '.git' not in path.relative_to(ROOT / 'third_party').parts
    }
    assert actual == set(meta['third_party_sha256'])
    for relative, before in meta['models_before'].items():
        path = ROOT / relative
        assert path.stat().st_size == before['size'] and path.stat().st_mtime_ns == before['mtime_ns']
        if full_models:
            assert sha(path) == before['sha256']
    subprocess.run(['git', 'diff', '--check'], cwd=ROOT, check=True)
    return {
        'commit_unchanged': meta['git_commit'], 'tracked_source_clean': True,
        'tracked_files_hash_verified': len(meta['tracked_source_sha256']),
        'historical_artifacts_hash_verified': len(meta['historical_artifacts_sha256']),
        'third_party_files_hash_verified': len(meta['third_party_sha256']),
        'completed_fault_archive_files_hash_verified': len(meta.get('fault_archive_sha256', {})),
        'models_preserved': True, 'models_full_sha256_verified': full_models,
    }


def diagnostics(record):
    blocks = Counter()
    read_blocks = Counter()
    write_blocks = Counter()
    rejected = 0
    nudges = 0
    reconcile_misuse = 0
    for step in record['steps']:
        if step['action'] == 'crm_pagination_gate_nudge':
            nudges += 1
        try:
            observation = json.loads(step['observation'])
        except (TypeError, ValueError):
            continue
        if not isinstance(observation, dict):
            continue
        if observation.get('code') == 'blocked':
            reason = observation.get('reason', '')
            blocks[reason] += 1
            if reason in ('ungrounded_read_email_argument', 'missing_crm_status_filter', 'cross_domain_date_filter_leakage', 'redundant_read_without_state_change'):
                read_blocks[reason] += 1
            else:
                write_blocks[reason] += 1
        rejected += observation.get('code') == 'tool_rejected'
        reconcile_misuse += observation.get('code') == 'reconciliation_not_allowed'
        if step['action'] == 'reconcile_action_state' and observation.get('code') == 'reconciliation_not_allowed':
            assert not observation.get('ok')
    error = record['error'] or ''
    lowered = error.lower()
    category = ''
    if error:
        category = ('context_limit' if 'context' in lowered else 'iteration_or_execution_time_limit'
                    if 'iteration limit or time limit' in lowered else 'timeout' if 'timeout' in lowered or 'timed out' in lowered
                    else 'parse_error' if 'parse' in lowered or 'jsondecode' in lowered else 'other_error')
    return {'blocks': dict(blocks), 'read_blocks': dict(read_blocks), 'write_blocks': dict(write_blocks),
            'crm_pagination_gate_nudge': nudges, 'tool_rejected': rejected,
            'reconciliation_misuse': reconcile_misuse, 'error_category': category}
