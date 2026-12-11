"""Wait for the running batch, then perform the requested independent verification."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

RUN = Path(__file__).resolve().parents[1]
STATE = RUN / 'audit/supervisor_status.json'


def status(state, **extra):
    STATE.write_text(json.dumps({'state': state, 'at_utc': datetime.now(timezone.utc).isoformat(), **extra}, ensure_ascii=False, indent=2) + '\n')


status('waiting_for_evaluation')
while True:
    current = json.loads((RUN / 'audit/official_process_status.json').read_text())
    if current.get('state') == 'failed':
        status('evaluation_failed', evaluation=current)
        raise SystemExit(1)
    if current.get('state') == 'completed':
        break
    time.sleep(5)
status('verifying')
with (RUN / 'verification.log').open('w') as stream:
    result = subprocess.run([sys.executable, str(RUN / 'audit/verify_official.py')], stdout=stream, stderr=subprocess.STDOUT)
status('complete' if result.returncode == 0 else 'verification_failed', returncode=result.returncode)
print(STATE.read_text(), flush=True)
