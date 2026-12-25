"""Versioned scaled-LP re-evaluation with preserved attempts and bounded workers."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import ctypes
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.many_objective_worker import execute, select_rates, sha, write
from scripts.run_formal_evaluation import execution_lock
from scripts.scaled_lp_plan import calibration_jobs, plan_counts

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def now():
    return datetime.now(timezone.utc).isoformat()


def verify(root):
    for name, expected in read(root/'manifest.json').items():
        if sha(root/name) != expected:
            raise ValueError(f'Experiment input changed: {name}')


def prepare(root, original, *, affected_methods=('epo', 'pmgda'),
            protocol_id='scaled-lp-reevaluation-20261002-v1'):
    p = read(original/'protocol.json')
    if (not affected_methods or len(affected_methods) != len(set(affected_methods))
            or not set(affected_methods) <= {'epo', 'pmgda'} or not protocol_id):
        raise ValueError('Invalid affected methods or protocol identity')
    p['protocol_id'] = protocol_id
    p.update(status='ready', execution_ready=True)
    available = {m['id']: m for m in p['methods']}
    p['methods'] = [available[m] for m in affected_methods]
    p['development']['methods'] = list(affected_methods)
    d, e = p['development'], p['evaluation']
    d['expected_runs'] = len(list(itertools.product(d['tasks'], affected_methods, d['learning_rates'], d['seeds'])))
    e['expected_slots'] = len(list(itertools.product(e['tasks'], affected_methods, e['seeds'])))
    p.pop('calibration', None)
    jobs = calibration_jobs(p)
    p['calibration'] = dict(jobs=jobs, gradient_updates=20, expected_runs=len(jobs))
    plan_counts(p)
    root.mkdir(parents=True, exist_ok=False)
    p['execution'] = dict(lp_scaling=True, per_job_timeout_seconds=10800,
        resume='completed and algorithm failures retained; incomplete attempts preserved and rerun',
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        original_protocol_sha256=sha(original/'protocol.json'), timing_role='shared-device diagnostic only')
    for ref in p['reference_fronts'].values():
        source = original/ref['path']
        target = root/'references'/source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source, target)
        if sha(target) != ref['sha256']:
            raise ValueError('Reference front changed')
        ref['path'] = target.relative_to(root).as_posix()
    for directory in ('libmoon', 'scripts'):
        for source in (ROOT/directory).rglob('*'):
            if source.is_file() and source.suffix in ('.py', '.json') and '__pycache__' not in source.parts:
                target = root/'source'/source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    for method in p['methods']:
        method['implementation_sha256'] = sha(root/'source'/method['implementation'])
    write(root/'protocol.json', p)
    write(root/'manifest.json', {f.relative_to(root).as_posix(): sha(f)
          for f in root.rglob('*') if f.is_file()})


def completed_attempt(job_dir, protocol_hash, job):
    """Never rerun terminal algorithm failures or select the best attempt."""
    for folder in sorted(job_dir.glob('attempt-*')):
        result = folder/'result.json'
        if not result.exists():
            continue
        row = read(result)
        if row['protocol_sha256'] != protocol_hash or not row['lp_scaling']:
            raise ValueError('Mixed protocol or scaling policy')
        if any(row[k] != job[k] for k in ('task', 'method', 'seed', 'learning_rate', 'phase')):
            raise ValueError('Mixed job identity')
        for name, expected in row['artifacts'].items():
            if sha(folder/name) != expected:
                raise ValueError('Result artifact changed')
        if row['status'] in ('completed', 'algorithm_error', 'timeout'):
            return row
        raise RuntimeError(f'Infrastructure/output failure requires diagnosis: {folder}')
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--prepare-from', type=Path)
    parser.add_argument('--job-file', type=Path)
    parser.add_argument('--affected-methods', nargs='+', default=['epo', 'pmgda'])
    parser.add_argument('--protocol-id', default='scaled-lp-reevaluation-20261002-v1')
    args = parser.parse_args()
    root = args.run_root.resolve()
    if args.prepare_from:
        prepare(root, args.prepare_from.resolve(), affected_methods=args.affected_methods,
                protocol_id=args.protocol_id)
        return
    verify(root)
    p = read(root/'protocol.json')
    plan_counts(p)
    tasks = {t['id']: t for t in p['tasks']}
    if args.job_file:
        job = read(args.job_file)
        execute(tasks[job['task']], job['method'], job['seed'], job['learning_rate'],
                p, root, Path(job['folder']), phase=job['phase'], lp_scaling=True,
                steps_override=20 if job['phase'] == 'calibration' else None,
                progress=lambda step: write(root/'progress.json', dict(job=job, step=step, updated=now())))
        return
    if ROOT != root/'source':
        raise RuntimeError('Run the snapshotted script, not mutable workspace code')
    with execution_lock(root):
        protected = False
        state = dict(status='running', pid=os.getpid(), started=now(), completed=0)
        child = None
        def update(**values):
            state.update(values, updated=now(), sleep_protection=protected)
            write(root/'state.json', state)
        def run(phase, jobs):
            rows = []
            for index, (task, method, rate, seed) in enumerate(jobs):
                nonlocal child
                verify(root)
                job = dict(task=task, method=method, learning_rate=rate, seed=seed, phase=phase)
                directory = root/phase/f'{index:04d}-{task}-{method}-lr{rate}-s{seed}'
                directory.mkdir(parents=True, exist_ok=True)
                row = completed_attempt(directory, sha(root/'protocol.json'), job)
                if row is None:
                    if shutil.disk_usage(root).free < 5*1024**3:
                        raise RuntimeError('Less than 5 GiB free')
                    attempts = list(directory.glob('request-*.json'))
                    folder = directory/f'attempt-{len(attempts):03d}'
                    job['folder'] = str(folder)
                    request = directory/f'request-{len(attempts):03d}.json'
                    write(request, job)
                    with (directory/f'worker-{len(attempts):03d}.log').open('w', encoding='utf-8') as log:
                        child = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
                            '--run-root', str(root), '--job-file', str(request)], cwd=ROOT,
                            stdout=log, stderr=subprocess.STDOUT)
                        update(phase=phase, job=index+1, jobs=len(jobs), current=job, child_pid=child.pid)
                        try:
                            code = child.wait(timeout=p['execution']['per_job_timeout_seconds'])
                        except subprocess.TimeoutExpired:
                            subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], capture_output=True)
                            child.wait()
                            folder.mkdir(exist_ok=True)
                            write(folder/'result.json', dict(job, status='timeout', lp_scaling=True,
                                protocol_sha256=sha(root/'protocol.json'), artifacts={},
                                error='Predetermined 10800-second worker deadline exceeded'))
                            code = 0
                    if code:
                        raise RuntimeError(f'Worker interrupted: {directory}; attempt retained')
                    row = completed_attempt(directory, sha(root/'protocol.json'), job)
                    if row is None:
                        raise RuntimeError('Worker returned without a terminal result')
                rows.append(row)
                write(root/f'{phase}-results.json', rows)
                update(completed=state['completed']+1, last_status=row['status'])
            return rows
        try:
            if os.name == 'nt':
                protected = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
                if not protected:
                    raise RuntimeError('Idle sleep protection failed')
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable')
            write(root/'environment.json', dict(python=sys.version, torch=torch.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), started=now()))
            update()
            calibration = run('calibration', calibration_jobs(p))
            if any(r['status'] != 'completed' for r in calibration):
                raise RuntimeError('Calibration failed')
            d = p['development']
            rows = run('development', list(itertools.product(d['tasks'], d['methods'], d['learning_rates'], d['seeds'])))
            selection = select_rates(rows, p)
            write(root/'selection.json', selection)
            jobs, blocked = [], []
            for task, method, seed in itertools.product(p['evaluation']['tasks'], d['methods'], p['evaluation']['seeds']):
                choice = selection[method][str(tasks[task]['objectives'])]
                if choice['status'] != 'selected':
                    blocked.append(dict(task=task, method=method, seed=seed, status='not_run_development_failed'))
                else:
                    jobs.append((task, method, choice['learning_rate'], seed))
            write(root/'evaluation-binding.json', dict(selection_sha256=sha(root/'selection.json'), jobs=jobs, blocked=blocked))
            final = run('evaluation', jobs)
            write(root/'final-slots.json', final+blocked)
            update(status='completed', final_completed=sum(r['status']=='completed' for r in final), blocked=len(blocked))
        except BaseException as exc:
            if child is not None and child.poll() is None:
                subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], capture_output=True)
            update(status='stopped', error=str(exc))
            raise
        finally:
            if protected:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            protected = False
            update()


if __name__ == '__main__':
    main()
