"""Frozen sequential runner; no automatic restarts or result-dependent retries."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from datetime import datetime, timezone
import itertools
import json
import shutil
import traceback
import numpy as np
import torch
from scripts.many_objective_worker import execute, select_rates, sha, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--calibration', action='store_true')
    args = parser.parse_args()
    root = args.run_root.resolve()
    protocol = json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    for name, digest in json.loads((root/'manifest.json').read_text()).items():
        if sha(root/name) != digest:
            raise ValueError(f'Frozen file changed: {name}')
    tasks = {t['id']: t for t in protocol['tasks']}
    state = dict(pid=os.getpid(), started=datetime.now(timezone.utc).isoformat(), status='running',
                 protocol_sha256=sha(root/'protocol.json'), completed=0)
    status_path = root/('CALIBRATION.json' if args.calibration else 'ACTIVE_RUN.json')
    def update(**values):
        state.update(values, updated=datetime.now(timezone.utc).isoformat())
        write(status_path, state)
    def verify(row, folder):
        if row['protocol_sha256'] != sha(root/'protocol.json'):
            raise ValueError('Mixed protocols')
        for name, digest in row['artifacts'].items():
            if sha(folder/name) != digest:
                raise ValueError('Result artifact changed')
    def run(phase, jobs):
        rows = []
        for i, (task, method, rate, seed) in enumerate(jobs):
            if shutil.disk_usage(root).free < 5*1024**3:
                raise RuntimeError('Less than 5 GiB free; stopping before next job')
            folder = root/phase/f'{i:04d}-{task}-{method}-lr{rate}-s{seed}'
            update(phase=phase, job=i+1, jobs=len(jobs), task=task, method=method, seed=seed, step=0)
            row = execute(tasks[task], method, seed, rate, protocol, root, folder, phase=phase,
                          steps_override=20 if args.calibration else None,
                          progress=lambda step: update(step=step))
            verify(row, folder)
            rows.append(row)
            write(root/f'{phase}-results.json', rows)
            update(completed=state['completed']+1, last_status=row['status'])
            if row['status'] in ('oom', 'infrastructure_error', 'invalid_output'):
                raise RuntimeError(f"Audit/infrastructure stop: {folder}: {row.get('error')}")
        return rows
    try:
        update()
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        write(root/('calibration-environment.json' if args.calibration else 'environment.json'),
              dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), numpy=np.__version__,
                   source=str(Path(__file__).resolve()), pid=os.getpid()))
        if args.calibration:
            jobs = [(f'dtlz2-m{m}', method['id'], None if method['id']=='nsga2' else .003, 900)
                    for m in (3, 5) for method in protocol['methods']]
            rows = run('calibration', jobs)
            if any(r['status'] != 'completed' for r in rows):
                raise RuntimeError('Calibration did not pass every method contract')
            update(status='completed')
            return
        calibration = json.loads((root/'CALIBRATION.json').read_text())
        if calibration['status'] != 'completed':
            raise RuntimeError('Calibration gate not passed')
        d = protocol['development']
        jobs = list(itertools.product(d['tasks'], d['methods'], d['learning_rates'], d['seeds']))
        rows = run('development', jobs)
        selection = dict(protocol_sha256=sha(root/'protocol.json'), selections=select_rates(rows, protocol))
        write(root/'selection.json', selection)
        selection_sha = sha(root/'selection.json')
        jobs, blocked = [], []
        for task, method, seed in itertools.product(protocol['evaluation']['tasks'],
                                                    [m['id'] for m in protocol['methods']],
                                                    protocol['evaluation']['seeds']):
            choice = None if method == 'nsga2' else selection['selections'][method][str(tasks[task]['objectives'])]
            if choice and choice['status'] != 'selected':
                blocked.append(dict(task=task, method=method, seed=seed, status='not_run_development_failed'))
            else:
                jobs.append((task, method, None if choice is None else choice['learning_rate'], seed))
        write(root/'evaluation-binding.json', dict(selection_sha256=selection_sha, jobs=jobs, blocked=blocked))
        update(selection_sha256=selection_sha, blocked_final_slots=len(blocked))
        final = run('evaluation', jobs)
        write(root/'final-slots.json', final+blocked)
        update(status='completed', final_completed=sum(r['status']=='completed' for r in final),
               final_slots=len(final)+len(blocked))
    except Exception:
        (root/('calibration-fatal.log' if args.calibration else 'fatal.log')).write_text(traceback.format_exc())
        update(status='failed')
        raise


if __name__ == '__main__':
    main()
