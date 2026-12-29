"""Bounded crash recovery for a running development worker on Windows.

No score-based retries, no killing hung workers, no boot-time registration.
Recorded failures stop for inspection. Unexpected process loss resumes the
frozen grid via its explicit epoch-resume adapter, at most three times.
"""
import argparse
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.windows_training_awake import api, process_creation, require
from scripts.status_json import read_json, write_json


ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    try:
        return read_json(path)
    except FileNotFoundError:
        return {}


def write(path, data):
    write_json(path, data)


def attach(kernel, pid, creation):
    handle = require(kernel.OpenProcess(0x00100000 | 0x1000, False, pid))
    if process_creation(kernel, handle) != creation:
        kernel.CloseHandle(handle)
        raise ValueError('Process identity mismatch; refusing reused PID')
    return handle


def identity(pid):
    kernel = api(); handle = require(kernel.OpenProcess(0x1000, False, pid))
    try:
        return dict(pid=pid, creation=process_creation(kernel, handle))
    finally:
        kernel.CloseHandle(handle)


def decision(output, worker, attempt=None):
    """Called only after its held process handle is signaled as exited."""
    active = read(output/'ACTIVE_RUN.json')
    if active.get('pid') == worker['pid'] and active.get('status') == 'completed':
        return 'completed'
    if attempt and (attempt/'worker-error.json').exists():
        return 'recorded_failure'
    stopped = read(output/'STOPPED.json')
    created_unix = (worker['creation'] - 116444736000000000)/10_000_000
    if (stopped.get('pid') == worker['pid'] and
            (output/'STOPPED.json').stat().st_mtime >= created_unix):
        return 'recorded_failure'
    if active.get('pid') == worker['pid'] and active.get('status') == 'stopped':
        return 'recorded_failure'
    for folder in (output/'runs').iterdir():
        if not (folder/'result.json').exists() and any((folder/n).exists() for n in ('failure.json','error.log')):
            return 'recorded_failure'
    return 'unexpected_exit'


def supervise(output, folder, worker, *, launch, max_restarts=3, delay=60, poll=2):
    """State machine also exercised with actual short-lived fixture processes."""
    kernel = api(); attempt = None
    journal_path = folder/'journal.json'
    journal = read(journal_path) or dict(created_at=now(), initial_worker=worker, attempts=[])
    write(journal_path, journal)
    status_path = folder/'status.json'
    def state(status, **extra):
        write(status_path, dict(updated_at=now(), watchdog_pid=os.getpid(), status=status,
            worker=worker, restarts_used=len(journal['attempts']), max_restarts=max_restarts, **extra))
    try:
        while True:
            handle = attach(kernel, worker['pid'], worker['creation'])
            state('watching')
            try:
                while True:
                    if (folder/'DISABLE_AUTO_RESTART').exists():
                        state('disabled_by_stop_file'); return
                    waited = kernel.WaitForSingleObject(handle, int(poll*1000))
                    if waited == 0:
                        break
                    if waited != 258:
                        raise ct.WinError(ct.get_last_error())
            finally:
                kernel.CloseHandle(handle)
            outcome = decision(output, worker, attempt)
            if outcome != 'unexpected_exit':
                state(outcome); return
            if len(journal['attempts']) >= max_restarts:
                state('restart_limit_reached'); return
            state('waiting_before_restart', delay_seconds=delay)
            deadline = time.monotonic()+delay
            while time.monotonic() < deadline:
                if (folder/'DISABLE_AUTO_RESTART').exists():
                    state('disabled_by_stop_file'); return
                time.sleep(min(poll, max(0, deadline-time.monotonic())))
            attempt = folder/f'restart-{len(journal["attempts"])+1:03d}'
            attempt.mkdir(parents=True, exist_ok=False)
            # Count before launch so a failed launch cannot cause infinite retries.
            record = dict(at=now(), prior_worker=worker, attempt=str(attempt),
                          reason='Unexpected process exit; exact external cause unknown. No recorded failure. Same frozen configuration and seed required.')
            journal['attempts'].append(record); write(journal_path,journal)
            worker = launch(attempt, record['reason'])
            record['replacement_worker'] = worker; write(journal_path,journal)
    except BaseException as exc:
        state('supervisor_error',error=f'{type(exc).__name__}: {exc}')
        raise


def start_awake(worker, folder):
    guard_status = folder/'awake.json'
    with (folder/'awake.stdout.log').open('wb') as out, (folder/'awake.stderr.log').open('wb') as err:
        subprocess.Popen([sys.executable,'-u','-m','scripts.windows_training_awake',
            '--pid',str(worker['pid']),'--creation-filetime',str(worker['creation']),
            '--status',str(guard_status)],cwd=ROOT,stdout=out,stderr=err,
            creationflags=subprocess.CREATE_NO_WINDOW)
    deadline = time.monotonic()+15
    while time.monotonic()<deadline:
        status=read(guard_status)
        if (status.get('target_pid')==worker['pid'] and
                status.get('target_creation_filetime')==worker['creation'] and
                status.get('status') in ('holding_on_ac','released_on_battery_or_unknown_power')):
            return
        time.sleep(.1)
    raise RuntimeError('Awake guard did not start for the exact process identity')


def worker_main(output, attempt, reason):
    """Runs inside the replacement worker; report its real PID, not venv launcher."""
    worker = identity(os.getpid()); write(attempt/'worker.json',worker)
    try:
        start_awake(worker,attempt)
        from scripts.run_tabular_development_resumable import main
        sys.argv = ['resume','--output',str(output),'--reason',reason]
        main()
    except BaseException as exc:
        write(attempt/'worker-error.json',dict(at=now(),worker=worker,error=f'{type(exc).__name__}: {exc}'))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--pid',type=int)
    parser.add_argument('--creation',type=int)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--reason',default='')
    args=parser.parse_args(); output=args.output.resolve(); folder=args.folder.resolve()
    if args.worker:
        worker_main(output,folder,args.reason); return
    if args.pid is None or args.creation is None:
        parser.error('Existing worker PID and creation FILETIME are required')
    kernel=api(); mutex=require(kernel.CreateMutexW(None,False,
        'Local\\LibMOONWatchdog-'+hashlib.sha256(str(output).lower().encode()).hexdigest()[:24]))
    if ct.get_last_error()==183:
        kernel.CloseHandle(mutex); raise RuntimeError('A watchdog already owns this grid')
    try:
        folder.mkdir(parents=True,exist_ok=True)
        protected=['scripts/tabular_watchdog.py','scripts/windows_training_awake.py','scripts/status_json.py',
                   'scripts/run_tabular_development_resumable.py','scripts/tabular_resume_state.py',
                   'scripts/tabular_trial_resume.py','scripts/run_tabular_development_shared_gpu.py']
        hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in protected}
        write(folder/'policy.json',dict(created_at=now(),source_sha256=hashes,
            max_restarts=3,backoff_seconds=60,retry_recorded_errors=False,
            authorization='Restart interrupted jobs under the configured recovery policy.',
            scope='Current Windows session; no boot or login task; no forced worker termination'))
        # Covers the gap after a crashed worker releases its own power requests.
        # This request is released when the supervisor completes or stops.
        start_awake(identity(os.getpid()),folder)
        def launch(attempt,reason):
            for name,digest in hashes.items():
                if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
                    raise ValueError(f'Watchdog/recovery source changed: {name}')
            env=os.environ.copy()
            for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
                env[key]='1'
            env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'; env.pop('CUDA_VISIBLE_DEVICES',None)
            with (attempt/'stdout.log').open('wb') as out,(attempt/'stderr.log').open('wb') as err:
                child=subprocess.Popen([sys.executable,'-u','-m','scripts.tabular_watchdog','--worker',
                    '--output',str(output),'--folder',str(attempt),'--reason',reason],
                    cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            deadline=time.monotonic()+60
            while not (attempt/'worker.json').exists():
                if child.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('Replacement failed to publish process identity; no further automatic launch')
                time.sleep(.2)
            return read(attempt/'worker.json')
        supervise(output,folder,dict(pid=args.pid,creation=args.creation),launch=launch)
    finally:
        kernel.CloseHandle(mutex)


if __name__=='__main__':
    main()
