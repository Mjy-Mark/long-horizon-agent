"""Run unchanged experiment entrypoints, isolating only artifact destinations."""
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys
import threading
from unittest.mock import patch

ROOT = Path('/home/mark/mydata/ws/long-horizon-agent')
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODE = sys.argv[1]
assert MODE in ('fault', 'official')
meta = json.loads((RUN / 'provenance.json').read_text())
assert meta['offline_tests_passed'] == 122
original_write = Path.write_text
redirects = []
lock = threading.Lock()
module = importlib.import_module('experiments.run_expanded_fault_injection_eval' if MODE == 'fault' else 'experiments.run_full_workbench_eval')
namespace = 'expanded-fault-injection-qwen' if MODE == 'fault' else 'official-workbench-210'


def isolated_write(path, data, *args, **kwargs):
    absolute = path.resolve()
    if absolute.parent in (ROOT / 'experiments/results', ROOT / 'experiments/manifests'):
        payload = json.loads(data)
        target_dir = ROOT / 'runs' / namespace / payload['batch_id']
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / absolute.name

        def rewrite(value):
            if isinstance(value, str) and value.startswith(('experiments/results/', 'experiments/manifests/')):
                return str((target_dir / Path(value).name).relative_to(ROOT))
            if isinstance(value, dict):
                return {key: rewrite(item) for key, item in value.items()}
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            return value

        data = json.dumps(rewrite(payload), ensure_ascii=False, indent=2) + '\n'
        assert not target.exists(), target
        redirects.append({'requested': str(absolute), 'actual': str(target)})
        return original_write(target, data, *args, **kwargs)
    return original_write(path, data, *args, **kwargs)


if MODE == 'fault':
    original_case = module._evaluate_one_case

    def checkpoint_case(**kwargs):
        result = original_case(**kwargs)
        with lock:
            with (RUN / 'audit/fault_checkpoint.jsonl').open('a') as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            print(f"[fault] {result['case_index']}: {result['domain_group']} {result['failure_phase']} correct={result['official_correct']} protocol={result['recovery_protocol_success']} error={result['error']!r}", flush=True)
        return result

    module._evaluate_one_case = checkpoint_case

sys.argv = [str(Path(module.__file__))] + ['--methods', 'improved_2_v2', '--model', 'longagent-qwen', '--workers', '2', '--max-iterations', '15', '--temperature', '0']
if MODE == 'official':
    sys.argv += ['--tool-selection', 'domains_mapped', '--batch-id', RUN.name]
status = {'mode': MODE, 'argv': sys.argv[:], 'started_at_utc': datetime.now(timezone.utc).isoformat()}
original_write(RUN / f'audit/{MODE}_process_status.json', json.dumps(status, ensure_ascii=False, indent=2) + '\n')
try:
    with patch.object(Path, 'write_text', isolated_write):
        module.main()
    status.update(state='completed', returncode=0)
except BaseException as exc:
    status.update(state='failed', returncode=1, error=f'{type(exc).__name__}: {exc}')
    raise
finally:
    status['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    original_write(RUN / f'audit/{MODE}_artifact_redirects.json', json.dumps(redirects, ensure_ascii=False, indent=2) + '\n')
    original_write(RUN / f'audit/{MODE}_process_status.json', json.dumps(status, ensure_ascii=False, indent=2) + '\n')
