import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import urllib.request

ROOT = Path('/home/mark/mydata/ws/long-horizon-agent')
RUN = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def service_check():
    active = json.loads(Path('/tmp/longagent-llama-active-server.json').read_text())
    result = {'pid': active['pid']}
    for route in ('health', 'v1/models'):
        with urllib.request.urlopen('http://127.0.0.1:8080/' + route, timeout=10) as response:
            result[route] = json.load(response)
    result['process'] = subprocess.check_output(['ps', '-p', str(active['pid']), '-o', 'pid=,args='], text=True).strip()
    result['server_metadata'] = json.loads(Path(active['metadata_path']).read_text())
    result['gpu_memory'] = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,memory.free', '--format=csv,noheader'], text=True).strip()
    result['recorded_at_utc'] = datetime.now(timezone.utc).isoformat()
    assert result['health'] == {'status': 'ok'}
    assert any(item['id'] == 'longagent-qwen' for item in result['v1/models']['data'])
    for token in ('Qwen3-14B-Q4_K_M.gguf', '--reasoning off', '--parallel 2', '--ctx-size 32768'):
        assert token in result['process'], token
    return result


def main():
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    assert commit.startswith('3182779'), commit
    clean = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True)
    assert not clean, clean
    tests = (RUN / 'audit/unittest.log').read_text()
    assert 'Ran 122 tests' in tests and tests.strip().endswith('OK')
    subprocess.run(['git', 'diff', '--check'], cwd=ROOT, check=True)
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    tracked_hashes = {name: sha(ROOT / name) for name in tracked if name and (ROOT / name).is_file()}
    historical = {}
    for folder in ('runs', 'experiments/results', 'experiments/manifests'):
        for path in (ROOT / folder).rglob('*'):
            if path.is_file() and RUN not in path.parents:
                historical[str(path.relative_to(ROOT))] = sha(path)
    third_party = {
        str(path.relative_to(ROOT)): sha(path)
        for path in (ROOT / 'third_party').rglob('*')
        if path.is_file() and '.git' not in path.relative_to(ROOT / 'third_party').parts
    }
    models = {
        str(path.relative_to(ROOT)): {'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns, 'sha256': sha(path)}
        for path in (ROOT / '.runtime').glob('*.gguf')
    }
    snapshots = RUN / 'code_snapshot'
    for name in tracked:
        if name.endswith('.py') and (ROOT / name).is_file():
            target = snapshots / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
    service = service_check()
    (RUN / 'service_before.json').write_text(json.dumps(service, ensure_ascii=False, indent=2) + '\n')
    meta = {
        'batch_id': RUN.name, 'git_commit': commit,
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'git_status_before': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'tracked_source_sha256': tracked_hashes, 'historical_artifacts_sha256': historical,
        'third_party_sha256': third_party, 'models_before': models,
        'service_before': service, 'offline_tests_passed': 122,
        'expected_config': {'method': 'improved_2_v2', 'model': 'longagent-qwen', 'tool_selection': 'domains_mapped', 'workers': 2, 'max_iterations': 15, 'temperature': 0.0},
        'artifact_routing': 'Unmodified entrypoints; redirect only results/manifests write_text into their new batch directories.',
    }
    (RUN / 'provenance.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'commit': commit, 'tracked_clean': True, 'offline_tests': 122, 'historical_files': len(historical), 'third_party_files': len(third_party), 'models': models, 'service': service['process']}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
