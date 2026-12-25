"""Final-grid worker and bounded crash supervisor, with epoch resume and AC awake."""
import argparse
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

from scripts.tabular_watchdog import ROOT, identity, read, write, start_awake, supervise
from scripts.windows_training_awake import api, require


def execute(output, reason):
    from scripts import run_tabular_evaluation as base
    from scripts import tabular_final_pipeline as pipeline
    from scripts.recover_tabular_evaluation import recover_stage
    from scripts.tabular_final_resume import resume_final
    with base.execution_lock(ROOT/'benchmarks/formal-synthetic-evaluation'),base.execution_lock(output):
        protocol=base.validate(output);sources={}
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        write(output/'execution-amendments'/stamp/'entrypoint.json',dict(
            at=base.now(),pid=os.getpid(),entrypoint='scripts.tabular_final_watchdog',reason=reason,
            protocol_digest=base.digest(protocol),policy='shared_gpu_quality_only_with_epoch_recovery',
            source_sha256={n:base.sha(ROOT/n) for n in ['scripts/tabular_final_watchdog.py','scripts/tabular_final_resume.py']},
            preserves='Frozen source, runtime, data, seeds, selected budgets, full audits, test access gate'))
        runs=output/'runs'
        for job in protocol['plan']['jobs']:
            folder=runs/job['job_id']
            if not folder.exists() or (folder/'result.json').exists():continue
            training=folder/'training';test=folder/'test'
            if training.exists() and not (training/'result.json').exists():
                if any((training/n).exists() for n in ('failure.json','error.log')):
                    raise ValueError('Recorded training error must not be retried')
                archived=recover_stage(output,job['job_id'],'training',reason)
                sources[str(training.resolve())]=Path(archived['archive'])
            elif not training.exists():
                # A prior recovery may have died after archiving but before copying.
                attempts=sorted((output/'interruptions'/job['job_id']/'training').glob('attempt-*'))
                if attempts:sources[str(training.resolve())]=attempts[-1]
            if test.exists() and not (test/'COMPLETE.json').exists():
                recover_stage(output,job['job_id'],'test',reason)
        original=pipeline.train_final
        def dispatch(plan,job_id,folder,**kwargs):
            source=sources.get(str(Path(folder).resolve()))
            if source is not None:
                return resume_final(plan,job_id,folder,**kwargs,source=source,reason=reason)
            return original(plan,job_id,folder,**kwargs)
        with patch.object(pipeline,'train_final',dispatch):base.run(output)


def worker(output,folder,reason):
    folder.mkdir(parents=True,exist_ok=True)
    write(folder/'worker.json',identity(os.getpid()))
    try:
        start_awake(identity(os.getpid()),folder)
        execute(output,reason)
    except BaseException as exc:
        failure=dict(error=f'{type(exc).__name__}: {exc}',pid=os.getpid(),
                     time=datetime.now(timezone.utc).isoformat())
        write(folder/'worker-error.json',failure)
        # Also covers the initial worker attached by the supervisor, whose
        # session folder is separate from the later numbered restart attempts.
        write(output/'STOPPED.json',failure)
        active=read(output/'ACTIVE_RUN.json')
        if active.get('pid')==os.getpid():
            write(output/'ACTIVE_RUN.json',dict(active,status='stopped',error=failure['error']))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--pid',type=int);parser.add_argument('--creation',type=int)
    parser.add_argument('--reason',default='Initial selected final-grid execution')
    args=parser.parse_args();output=args.output.resolve();folder=args.folder.resolve()
    if args.worker:
        worker(output,folder,args.reason);return
    if args.pid is None or args.creation is None:parser.error('Current worker identity required')
    kernel=api();mutex=require(kernel.CreateMutexW(None,False,
        'Local\\LibMOONWatchdog-'+hashlib.sha256(str(output).lower().encode()).hexdigest()[:24]))
    if ct.get_last_error()==183:
        kernel.CloseHandle(mutex);raise RuntimeError('Grid already supervised')
    try:
        folder.mkdir(parents=True,exist_ok=True)
        start_awake(identity(os.getpid()),folder)
        write(folder/'policy.json',dict(max_restarts=3,backoff_seconds=60,phase='evaluation',
            checkpoint_recovery='last committed complete training epoch',boot_startup=False))
        def launch(attempt,reason):
            env=os.environ.copy()
            for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):env[name]='1'
            env['CUBLAS_WORKSPACE_CONFIG']=':4096:8';env.pop('CUDA_VISIBLE_DEVICES',None)
            with (attempt/'stdout.log').open('wb') as out,(attempt/'stderr.log').open('wb') as err:
                child=subprocess.Popen([sys.executable,'-u','-m','scripts.tabular_final_watchdog',
                    '--worker','--output',str(output),'--folder',str(attempt),'--reason',reason],
                    cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            deadline=time.monotonic()+60
            while not (attempt/'worker.json').exists():
                if child.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('Final worker failed to publish its identity')
                time.sleep(.2)
            return read(attempt/'worker.json')
        supervise(output,folder,dict(pid=args.pid,creation=args.creation),launch=launch)
    finally:kernel.CloseHandle(mutex)


if __name__=='__main__':main()
