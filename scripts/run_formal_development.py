"""Frozen development grid; final evaluation seeds cannot be launched here."""
from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
import json
import hashlib
import itertools
import importlib.metadata
import time
import zipfile
import traceback
from datetime import datetime, timezone
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.benchmark_vlmop1 import make_gradient,seed_everything,write_json,config_digest
from scripts.evaluation_costs import CostAudit
from scripts.formal_metrics import quality,reference_front,select_development
from scripts.synthetic_suite import objectives
from libmoon.util.problems import get_problem


def now():return datetime.now(timezone.utc).isoformat()


def main():
    out=ROOT/'benchmarks/formal-synthetic-development'
    design=json.loads((ROOT/'docs/evaluation_protocol.json').read_text())
    s=design['synthetic']
    assert s['device']=='cuda' and s['dtype']=='float64' and torch.cuda.is_available()
    assert not set(s['development_seeds'])&set(s['evaluation_seeds'])
    assert not set(s['development_seeds'])&{0,1,2,3,4,7}
    paths=list((ROOT/'libmoon').rglob('*.py'))+list((ROOT/'libmoon/config').rglob('*.json'))
    paths += [ROOT/'scripts'/name for name in ['run_formal_development.py','formal_metrics.py',
        'evaluation_costs.py','benchmark_vlmop1.py','synthetic_suite.py']]
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    protocol=dict(id='synthetic-development-v1',phase='development',status='frozen',synthetic=s,
        source_sha256=hashes,design_sha256=hashlib.sha256((ROOT/'docs/evaluation_protocol.json').read_bytes()).hexdigest(),
        runtime=dict(python=sys.version,executable=sys.executable,gpu=torch.cuda.get_device_name(0),
            versions={name:importlib.metadata.version(name) for name in ['torch','numpy','scipy','cvxpy','cvxopt','pymoo']}),
        history_timing='pre_update',audit_recording=True,threads=1,attempt_policy='one attempt; failures retained',
        all_previously_used_seeds=[0,1,2,3,4,7],expected_runs=90,
        estimate='About 50 minutes from six-path 100-step calibration; not a speed comparison')
    if (out/'protocol.json').exists():
        assert json.loads((out/'protocol.json').read_text())==protocol,'Frozen protocol changed; use a new version'
    write_json(out/'protocol.json',protocol)
    digest=config_digest(protocol)
    if not (out/'source.zip').exists():
        with zipfile.ZipFile(out/'source.zip','w',zipfile.ZIP_DEFLATED) as z:
            for name in hashes:z.write(ROOT/name,name)
            z.write(ROOT/'docs/evaluation_protocol.json','design/evaluation_protocol.json')
    for task in s['development_tasks']:
        np.save(out/f"{task['id']}-reference.npy",reference_front(task['name'],s['front_samples']))
    jobs=list(itertools.product(s['development_tasks'],s['methods'],s['development_seeds'],s['learning_rates']))
    assert len(jobs)==90
    records=[]
    for index,(task,method,seed,lr) in enumerate(jobs):
        fields=dict(phase='development',task=task['id'],method=method['id'],seed=seed,learning_rate=lr,protocol_digest=digest)
        identity=config_digest(fields)[:24];folder=out/'runs'/identity
        if (folder/'result.json').exists():
            record=json.loads((folder/'result.json').read_text())
            assert all(record[k]==v for k,v in fields.items())
            records.append(record);continue
        folder.mkdir(parents=True,exist_ok=True)
        seed_everything(seed);torch.set_default_dtype(torch.float64)
        problem=get_problem(task['name'],n_var=task['n_var'])
        size=s['particles'];budget=size*(s['updates']+1)
        lower=np.asarray(problem.lbound);upper=np.asarray(problem.ubound)
        margin=s['initialization_margin']
        initial=np.random.default_rng(seed).uniform(lower+margin*(upper-lower),upper-margin*(upper-lower),(size,task['n_var']))
        weights=np.linspace(s['preference_margin'],1-s['preference_margin'],size)
        prefs=np.column_stack([weights,1-weights])
        record=dict(fields,run_id=identity,attempt=1,started_at=now(),device='cuda',dtype='float64',
            requested_updates=s['updates'],requested_objective_points=budget,preference_meaning=method['preference_meaning'])
        audit=CostAudit(problem,budget);tick=time.perf_counter()
        try:
            name='mgdaub' if method['id']=='mgda' else method['id']
            solver=make_gradient('grad_'+name,problem,torch.tensor(prefs,device='cuda'),
                dict(steps=s['updates'],gradient_lr=lr),folder)
            solver.history_timing='pre_update';solver.tol=None;solver.hv_ref=np.asarray(task['hv_ref'])
            if name=='epo':
                assert all(lp.eps==method['options']['eps'] for lp in solver.core_solver.epo_lp_arr)
            if name=='pmgda':
                assert solver.core_solver.h_eps==method['options']['h_tol']
                assert solver.core_solver.sigma==method['options']['sigma']
            with audit:result=solver.solve(torch.tensor(initial,device='cuda'))
            torch.cuda.synchronize()
            record['audit_elapsed_seconds']=time.perf_counter()-tick
            assert result['n_iter']==s['updates'] and audit.points==budget
            x,y=result['x'],result['y']
            assert np.isfinite(x).all() and (x>=lower).all() and (x<=upper).all()
            np.testing.assert_allclose(y,objectives(task['name'],x),rtol=1e-10,atol=1e-12)
            all_x=np.concatenate([r['x'] for r in audit.evaluations]);all_y=np.concatenate([r['y'] for r in audit.evaluations])
            np.testing.assert_allclose(all_y,objectives(task['name'],all_x),rtol=1e-10,atol=1e-12)
            np.testing.assert_array_equal(all_x[:size],initial)
            np.testing.assert_array_equal(all_y[:-size].reshape(s['updates'],size,2),result['y_history'])
            metric=quality(y,reference_front(task['name'],s['front_samples']),task['hv_ref'],method['id'],prefs)
            np.savez_compressed(folder/'arrays.npz',initial=initial,preferences=prefs,x=x,y=y,
                evaluated_x=all_x,evaluated_y=all_y,batch_rows=np.array([len(r['x']) for r in audit.evaluations]))
            record.update(status='completed',metrics=metric,completed_updates=result['n_iter'],stop_reason=result['stop_reason'])
        except Exception as exc:
            status='oom' if isinstance(exc,torch.cuda.OutOfMemoryError) else 'nonfinite' if isinstance(exc,FloatingPointError) else 'invalid_output' if isinstance(exc,AssertionError) else 'algorithm_error'
            record.update(status=status,error_type=type(exc).__name__,error=str(exc))
            (folder/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
            if audit.evaluations:
                np.savez_compressed(folder/'prefix.npz',initial=initial,preferences=prefs,
                    x=np.concatenate([r['x'] for r in audit.evaluations]),y=np.concatenate([r['y'] for r in audit.evaluations]))
        record.update(finished_at=now(),counts=audit.summary())
        write_json(folder/'events.json',audit.events)
        record['artifacts']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file() and p.name!='result.json'}
        write_json(folder/'result.json',record);records.append(record)
        write_json(out/'progress.json',dict(recorded=len(records),planned=90,completed=sum(r['status']=='completed' for r in records),
            failures=sum(r['status']!='completed' for r in records),last_run=identity,updated_at=now()))
        print(f'{index+1}/90 {task["id"]} {method["id"]} seed={seed} lr={lr}: {record["status"]}',flush=True)
    for name,h in hashes.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    selection=select_development(records,s,digest)
    write_json(out/'selection.json',selection)
    print('Development grid complete; evaluation seeds were not executed.',flush=True)


if __name__=='__main__':main()
