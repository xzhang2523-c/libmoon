"""Execute a frozen, bounded repair study; preserve every attempt and original run."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.many_objective_worker import execute, sha, write
from scripts.run_formal_evaluation import execution_lock


def now():
    return datetime.now(timezone.utc).isoformat()


def verify(root):
    for name, expected in json.loads((root/'manifest.json').read_text()).items():
        if sha(root/name) != expected:
            raise ValueError(f'Frozen repair input changed: {name}')
    study = json.loads((root/'study.json').read_text())
    original = Path(study['original_root'])
    for name, expected in study['original_identity'].items():
        if sha(original/name) != expected:
            raise ValueError(f'Original evidence changed: {name}')
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--job', type=int)
    args = parser.parse_args()
    root = args.run_root.resolve()
    study = verify(root)
    if args.job is not None:
        import numpy as np
        import torch
        job = study['jobs'][args.job]
        protocol = json.loads((root/'protocol.json').read_text())
        task = next(t for t in protocol['tasks'] if t['id'] == job['task'])
        folder = root/'runs'/job['name']
        write(root/'environment.json', dict(python=sys.version, executable=sys.executable,
            torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name(0)))
        result = execute(task, job['method'], job['seed'], job['learning_rate'], protocol,
            root, folder, phase='evaluation', lp_scaling=job['lp_scaling'],
            progress=lambda step: write(root/'progress.json', dict(job=job['name'],
                step=step, requested_updates=protocol['budget']['gradient_updates'],
                pid=os.getpid(), updated_at=now())))
        with np.load(folder/'initial.npz') as actual, np.load(Path(study['original_root'])/
                     job['original_folder']/'initial.npz') as original:
            for name in ('x', 'preferences'):
                np.testing.assert_array_equal(actual[name], original[name])
        for name, expected in result['artifacts'].items():
            if sha(folder/name) != expected:
                raise ValueError('Repair result artifact changed')
        verify(root)
        return
    with execution_lock(root):
        if (root/'state.json').exists():
            raise FileExistsError('Existing attempt is preserved; no automatic restart')
        records = []
        protected = False
        try:
            if os.name == 'nt':
                protected = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
                if not protected:
                    raise RuntimeError('Failed to enable idle-sleep protection')
            write(root/'state.json', dict(status='running', pid=os.getpid(), started_at=now(),
                                         sleep_protection=protected, completed=0, planned=len(study['jobs'])))
            for index, job in enumerate(study['jobs']):
                verify(root)
                if (root/'runs'/job['name']).exists():
                    raise FileExistsError('Refusing to overwrite job output')
                with (root/(job['name']+'.log')).open('w', encoding='utf-8') as log:
                    child = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
                        '--run-root', str(root), '--job', str(index)], cwd=root/'source',
                        stdout=log, stderr=subprocess.STDOUT)
                    write(root/'state.json', dict(status='running', pid=os.getpid(), child_pid=child.pid,
                        job=job['name'], updated_at=now(), sleep_protection=protected,
                        completed=len(records), planned=len(study['jobs'])))
                    try:
                        code = child.wait(timeout=study['per_job_timeout_seconds'])
                    except subprocess.TimeoutExpired:
                        subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], capture_output=True)
                        code = 'timeout'
                result_path = root/'runs'/job['name']/'result.json'
                result = json.loads(result_path.read_text()) if result_path.exists() else {}
                record = dict(job=job, exit_code=code, status=result.get('status', 'timeout' if code=='timeout'
                    else 'infrastructure_error'), result_sha256=sha(result_path) if result_path.exists() else None)
                records.append(record)
                write(root/'outcomes.json', records)
                if code != 0 or record['status'] in ('infrastructure_error', 'oom', 'invalid_output'):
                    raise RuntimeError(f"Bounded study stopped: {job['name']} ({record['status']})")
            verify(root)
            status = 'completed'
        except Exception as error:
            status = 'stopped'
            write(root/'stop.json', dict(error=str(error), updated_at=now()))
            raise
        finally:
            if protected:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            write(root/'state.json', dict(status=locals().get('status', 'stopped'), pid=os.getpid(),
                updated_at=now(), completed=len(records), planned=len(study['jobs']), sleep_protection=False))


if __name__ == '__main__':
    main()
