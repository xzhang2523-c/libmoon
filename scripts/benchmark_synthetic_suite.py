"""Cross-problem fixed-budget baseline; explicit CPU execution in the CUDA environment."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import zipfile

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import libmoon
from libmoon.util.problems import get_problem
from libmoon.util.prefs import get_prefs
from scripts.benchmark_vlmop1 import make_gradient, seed_everything, metrics, write_json, config_digest
from scripts.synthetic_suite import PROBLEMS, METHODS, excluded, objectives, reference_front


def source_hashes():
    paths = list((ROOT/'libmoon').rglob('*.py')) + list((ROOT/'libmoon/config').rglob('*.json'))
    paths += [ROOT/'scripts'/name for name in ('benchmark_synthetic_suite.py','synthetic_suite.py',
               'report_synthetic_suite.py','benchmark_vlmop1.py')]
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def run_one(name, method, seed, config, output):
    folder = output/'runs'/name/method/f'seed-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'result.json'
    fingerprint = config_digest(config)
    if path.exists():
        record = json.loads(path.read_text(encoding='utf-8'))
        assert record['config_sha256'] == fingerprint
        return record
    record = dict(problem=name, method=method, seed=seed, device='cpu', config_sha256=fingerprint,
                  started_at=datetime.now(timezone.utc).isoformat())
    if excluded(name, method):
        record.update(status='not_applicable', reason=excluded(name, method))
        write_json(path, record)
        return record
    seed_everything(seed)
    spec = config['problems'][name]
    problem = get_problem(name, n_var=spec['n_var'])
    initial = np.random.default_rng(seed).uniform(spec['lower'], spec['upper'],
                                                 (config['solutions'],spec['n_var'])).astype(np.float32)
    prefs = get_prefs(config['solutions'], clip_eps=config['preference_epsilon'])
    reference = reference_front(name, config['reference_points'])
    x0 = torch.from_numpy(initial.copy())
    assert x0.device.type == prefs.device.type == 'cpu'
    with (folder/'solver.log').open('w', encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
        try:
            solver = make_gradient(method, problem, prefs, config, folder)
            solver.hv_ref = np.asarray(config['hv_reference'])
            tick = time.perf_counter()
            solved = solver.solve(x0)
            elapsed = time.perf_counter()-tick
            assert solved['n_iter'] == config['steps'] and solved['stop_reason'] == 'max_epochs'
            x,y = solved['x'],solved['y']
            assert np.isfinite(x).all() and (x>=spec['lower']).all() and (x<=spec['upper']).all()
            np.testing.assert_allclose(y,objectives(name,x),rtol=1e-5,atol=1e-6)
            history = np.asarray(solved['y_history'])
            np.testing.assert_array_equal(history[-1],y)
            initial_y = problem.evaluate(initial)
            points = [dict(step=0, **metrics(initial_y, reference, config['hv_reference']))]
            checkpoints = sorted(set(range(config['checkpoint_interval'],config['steps']+1,config['checkpoint_interval'])) | {config['steps']})
            for step in checkpoints:
                points.append(dict(step=step, **metrics(history[step-1],reference,config['hv_reference'])))
            np.savez_compressed(folder/'arrays.npz', x=x, y=y, initial=initial, initial_y=initial_y,
                                preferences=prefs.numpy(), objective_history=history)
            core = solver.core_solver
            diagnostics = getattr(core,'diagnostics',{})
            if hasattr(core,'epo_lp_arr'):
                diagnostics = dict(fallbacks=sum(p.fallback_count for p in core.epo_lp_arr),
                                   failures=sum(p.failure_count for p in core.epo_lp_arr))
            record.update(status='ok',completed_steps=config['steps'],train_seconds=elapsed,
                          metrics=metrics(y,reference,config['hv_reference']),history=points,diagnostics=diagnostics)
        except Exception as exc:
            record.update(status='failed',error_type=type(exc).__name__,error=str(exc))
            traceback.print_exc()
    record['finished_at'] = datetime.now(timezone.utc).isoformat()
    write_json(path,record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'benchmarks/synthetic-suite')
    parser.add_argument('--steps',type=int,default=500)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4])
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--worker',nargs=2,metavar=('PROBLEM','METHOD'))
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker:
        config = json.loads((output/'config.json').read_text(encoding='utf-8'))
        assert source_hashes()==config['source_sha256']
        failed = 0
        for seed in config['seeds']:
            record = run_one(*args.worker, seed, config, output)
            failed += record['status']=='failed'
            print(f'{args.worker} seed={seed}: {record["status"]}',flush=True)
        return int(failed>0)
    assert args.steps>0 and args.workers>0 and len(set(args.seeds))==len(args.seeds)
    assert Path(libmoon.__file__).resolve()==ROOT/'libmoon/__init__.py'
    packages=('torch','numpy','scipy','pymoo','cvxpy','cvxopt','matplotlib')
    runtime=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
                 imported_libmoon=libmoon.__file__,device='cpu',threads=1,
                 versions={p:importlib.metadata.version(p) for p in packages})
    config=dict(protocol='synthetic-suite-v1',problems=PROBLEMS,methods=list(METHODS),steps=args.steps,
                seeds=args.seeds,workers=args.workers,solutions=32,gradient_lr=0.01,preference_epsilon=0.001,
                reference_points=2000,hv_reference=[1.1,1.1],checkpoint_interval=50,
                history_timing='post_update',lp_failure_policy='raise',runtime=runtime,source_sha256=source_hashes())
    path=output/'config.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=config:
        raise ValueError('Different source/runtime/protocol; use a new output')
    write_json(path,config)
    if not (output/'source.zip').exists():
        with zipfile.ZipFile(output/'source.zip','w',zipfile.ZIP_DEFLATED) as archive:
            for name in config['source_sha256']:
                archive.write(ROOT/name,name)
    for name in PROBLEMS:
        np.savetxt(output/f'{name}-reference.csv',reference_front(name,config['reference_points']),
                   delimiter=',',header='f1,f2',comments='')
    def launch(name,method):
        with (output/f'{name}-{method}.log').open('a',encoding='utf-8') as log:
            process=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(output),
                                    '--worker',name,method],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        return name,method,process.returncode
    failed=0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(launch,name,method) for name in PROBLEMS for method in METHODS]
        for future in as_completed(futures):
            name,method,code=future.result()
            failed+=code!=0
            print(f'COMPLETE {name} {method}: exit={code}',flush=True)
    assert source_hashes()==config['source_sha256']
    return int(failed>0)


if __name__=='__main__':
    raise SystemExit(main())
