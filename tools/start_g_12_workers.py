"""Launch the validated continuation in a detached session, with persistent logs."""
import fcntl
import json
from pathlib import Path
import subprocess
import time

root = Path(__file__).resolve().parents[1]
with (root/'ABIDES/checkpoints/g-paper-ready-12-full/run.lock').open('rb') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
with (root/'ABIDES/g-paper-ready-12-full.log').open('ab',buffering=0) as log:
    process = subprocess.Popen(['bash',str(root/'tools/run_g_12_workers.sh')],
        cwd=str(root),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
        start_new_session=True)
time.sleep(2)
if process.poll() is not None:
    raise RuntimeError('trainer exited during startup: {}'.format(process.returncode))
(root/'ABIDES/checkpoints/g-paper-ready-12-full/launcher.json').write_text(
    json.dumps(dict(pid=process.pid,log=str(root/'ABIDES/g-paper-ready-12-full.log')),indent=2))
print('Detached learner PID:',process.pid,flush=True)
