"""Freeze, execute, or independently audit the selected final synthetic grid."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import sys
import argparse
import hashlib
import json
import platform
import importlib.metadata
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from scripts.prepare_formal_evaluation import digest, build_plan
from scripts.formal_run_worker import execute_run
from scripts.audit_formal_run import audit_run
from scripts.benchmark_vlmop1 import write_json


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()


def verify_hashes(base, hashes):
    base=Path(base).resolve()
    for name,expected in hashes.items():
        path=(base/name).resolve()
        if not path.is_relative_to(base) or sha(path)!=expected:
            raise ValueError(f'Frozen file mismatch: {name}')


def runtime():
    if not torch.cuda.is_available():raise RuntimeError('Frozen native evaluation requires CUDA')
    return dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
                gpu=torch.cuda.get_device_name(0),threads=1,
                versions={n:importlib.metadata.version(n) for n in ['torch','numpy','scipy','pymoo','cvxpy','cvxopt']})


@contextmanager
def execution_lock(output):
    """OS lock, released even if the process dies; never infer liveness from a file."""
    handle=(Path(output)/'execution.lock').open('a+b')
    if handle.tell()==0:handle.write(b'0');handle.flush()
    handle.seek(0)
    acquired=False
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        acquired=True
        yield
    finally:
        if acquired:
            handle.seek(0)
            if os.name=='nt':msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(handle,fcntl.LOCK_UN)
        handle.close()


def validate_preparation(plan):
    body={k:v for k,v in plan.items() if k!='preparation_digest'}
    if digest(body)!=plan['preparation_digest']:raise ValueError('Preparation digest mismatch')
    verify_hashes(ROOT,plan['evidence_sha256'])
    development=ROOT/'benchmarks/formal-synthetic-development'
    records=[read(p) for p in sorted((development/'runs').glob('*/result.json'))]
    expected=build_plan(read(development/'protocol.json'),records,read(development/'audited-selection.json'))
    if any(plan[k]!=v for k,v in expected.items()):raise ValueError('Prepared jobs differ from development selection')
    audit=read(development/'audit-progress.json')
    if not audit['full_grid_complete'] or not audit['selection_audited']:
        raise ValueError('Complete audited development required')


def freeze(preparation, output):
    plan=read(preparation)
    validate_preparation(plan)
    sources=list((ROOT/'libmoon').rglob('*.py'))+list((ROOT/'libmoon/config').rglob('*.json'))
    scripts=['run_formal_evaluation.py','formal_run_worker.py','audit_formal_run.py','audit_cost_events.py',
             'prepare_formal_evaluation.py','formal_problems.py','formal_metrics.py','evaluation_costs.py',
             'benchmark_vlmop1.py','synthetic_suite.py']
    sources += [ROOT/'scripts'/name for name in scripts]
    # Bind installed-package evidence without equating it with final experiment results.
    validation=ROOT/'docs/validation/wheel-20260926'
    verify_hashes(validation,read(validation/'manifest-sha256.json'))
    results=read(validation/'installed-cuda/test-summary.json')
    if results['failures'] or results['errors'] or results['skipped']:
        raise ValueError('Complete CUDA package validation required')
    protocol=dict(id='synthetic-evaluation-v1',phase='evaluation',status='frozen',
                  plan=plan,preparation_sha256=sha(preparation),runtime=runtime(),
                  source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(sources)},
                  package_validation_manifest_sha256=sha(validation/'manifest-sha256.json'),
                  history_timing='pre_update',attempt_policy='one attempt; no automatic retry',
                  batch_requires_grad_saved=True,timing_role='audit overhead included; not performance ranking')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(output/'source.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for name in protocol['source_sha256']:archive.write(ROOT/name,name)
    write_json(output/'protocol.json',protocol)
    print(f'Frozen {len(plan["jobs"])} jobs; no evaluation executed.',flush=True)


def identity(job, protocol):
    return dict(phase='evaluation',task=job['task'],method=job['method'],seed=job['seed'],
                learning_rate=job['learning_rate'],protocol_digest=digest(protocol))


def process_grid(protocol, output, *, execute=False):
    """Existing terminal records are audited; incomplete attempts are never retried."""
    output=Path(output)
    tasks={t['id']:t for t in protocol['plan']['synthetic']['evaluation_tasks']}
    jobs=protocol['plan']['jobs']
    expected={j['job_id'] for j in jobs}
    runs=output/'runs'
    if runs.exists() and any(p.name not in expected for p in runs.iterdir()):
        raise ValueError('Unexpected run directory')
    results=[]
    for index,job in enumerate(jobs):
        folder=runs/job['job_id']
        if job['status']=='development_failed':
            if folder.exists():raise ValueError('Development-failed method has an evaluation attempt')
            results.append(dict(job_id=job['job_id'],status='development_failed',completed=False,objective_rows_recomputed=0))
            continue
        if execute:
            verify_hashes(ROOT,protocol['source_sha256'])
            if folder.exists() and not (folder/'result.json').exists():
                raise RuntimeError(f'Incomplete attempt requires investigation; refusing retry: {folder}')
            if not folder.exists():
                execute_run(tasks[job['task']],job['method'],job['seed'],job['learning_rate'],
                            protocol['plan']['synthetic'],folder,phase='evaluation',protocol_digest=digest(protocol))
        if not (folder/'result.json').exists():continue
        verified=audit_run(folder,tasks[job['task']],protocol['plan']['synthetic'],identity(job,protocol))
        results.append(dict(job_id=job['job_id'],**verified))
        if execute:
            verify_hashes(ROOT,protocol['source_sha256'])
            write_json(output/'progress.json',dict(planned=len(jobs),recorded=len(results),
                completed=sum(r['completed'] for r in results),failures=sum(not r['completed'] for r in results),
                last_job=job['job_id'],updated_at=now()))
            print(f'{index+1}/{len(jobs)} {job["task"]} {job["method"]} seed={job["seed"]}: {verified["status"]}',flush=True)
    report=dict(planned=len(jobs),recorded=len(results),completed=sum(r['completed'] for r in results),
                failures=sum(not r['completed'] for r in results),missing=len(jobs)-len(results),
                full_grid_complete=len(results)==len(jobs),
                objective_rows_recomputed=sum(r['objective_rows_recomputed'] for r in results),
                protocol_digest=digest(protocol),runs=results)
    write_json(output/'audit-progress.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for name in ['freeze','run','audit']:mode.add_argument('--'+name,action='store_true')
    parser.add_argument('--preparation',type=Path,default=ROOT/'reports/formal-evaluation-preparation.json')
    parser.add_argument('--output',type=Path,default=ROOT/'benchmarks/formal-synthetic-evaluation')
    args=parser.parse_args()
    if args.freeze:return freeze(args.preparation,args.output)
    protocol=read(args.output/'protocol.json')
    validate_preparation(protocol['plan'])
    with zipfile.ZipFile(args.output/'source.zip') as archive:
        for name,h in protocol['source_sha256'].items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=h:raise ValueError('Frozen source archive mismatch')
    if args.run:
        verify_hashes(ROOT,protocol['source_sha256'])
        if runtime()!=protocol['runtime']:raise ValueError('Frozen runtime changed')
        with execution_lock(args.output):
            write_json(args.output/'ACTIVE_RUN.json',dict(pid=os.getpid(),started_at=now(),status='running'))
            report=process_grid(protocol,args.output,execute=True)
            write_json(args.output/'ACTIVE_RUN.json',dict(pid=os.getpid(),finished_at=now(),status='completed'))
    else:
        # Audit code must also match the frozen implementation. This avoids
        # silently using a changed helper against an old experiment.
        verify_hashes(ROOT,protocol['source_sha256'])
        report=process_grid(protocol,args.output)
    print(json.dumps({k:v for k,v in report.items() if k!='runs'},indent=2))


if __name__=='__main__':main()
