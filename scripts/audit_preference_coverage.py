"""Replay EPO/PMGDA with measured work counts and assigned-ray diagnostics.

Preserves the frozen 200-update protocol; this does not tune or replace methods.
The existing source benchmark is verified first; all new trajectories must match.
"""
import argparse
from datetime import datetime,timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shutil
import time
import traceback
from unittest.mock import patch
import zipfile

import cvxpy as cp
import numpy as np
from scipy.optimize import brentq
import torch
import libmoon
from libmoon import benchmark as bench
from libmoon.metrics import preference_ray_report
from libmoon.solver.gradient.methods import base_solver,pmgda_solver


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,value): path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def ray_front_targets(spec,preferences):
    """Independent canonical-front intersections, not learned from observations."""
    if spec['name']=='ZDT1':
        def front(t): return np.array([t,1-np.sqrt(t)])
        lower,upper=0.,1.
    else:
        n=spec['n_var']
        def front(t): return np.array([1-np.exp(-n*(t-1/np.sqrt(n))**2),1-np.exp(-n*(t+1/np.sqrt(n))**2)])
        lower,upper=-1/np.sqrt(n),1/np.sqrt(n)
    points=[]
    for ray in preferences:
        t=brentq(lambda t:front(t)[0]*ray[1]-front(t)[1]*ray[0],lower,upper,xtol=1e-14)
        points.append(front(t))
    return np.asarray(points)


def constraint_geometry(y,p,method):
    if method=='pmgda':
        u=p/np.linalg.norm(p)
        r=y-(y@u)*u
        h=np.linalg.norm(r)
        return float(h),r/h if h>0 else np.zeros_like(r)
    z=y/p; probability=z/z.sum()
    h=np.sum(probability*np.log(len(y)*probability))
    return float(h),(np.log(len(y)*probability)-h)/p/z.sum()


def coverage(y,targets):
    distance=np.linalg.norm(y-targets,axis=1)
    angles=np.sort(np.degrees(np.arctan2(y[:,1],y[:,0])))
    target_angles=np.sort(np.degrees(np.arctan2(targets[:,1],targets[:,0])))
    return dict(assigned_front_distance=distance.tolist(),mean_assigned_front_distance=float(distance.mean()),
        max_assigned_front_distance=float(distance.max()),objective1_range=[float(y[:,0].min()),float(y[:,0].max())],
        angle_span_degrees=float(angles[-1]-angles[0]),largest_internal_angle_gap_degrees=float(np.diff(angles).max()),
        target_angle_span_degrees=float(target_angles[-1]-target_angles[0]))


def run_one(config,spec,seed,method,parent,folder,device):
    folder.mkdir(parents=True)
    old=np.load(parent/'arrays.npz')
    problem=bench.RecordedProblem(bench.get_problem(spec['name'],n_var=spec['n_var']))
    prefs=torch.tensor(old['preferences'],device=device,dtype=torch.float64)
    solver=bench.make_solver(method,problem,prefs,config)
    core=solver.core_solver
    original_alpha=core.get_alpha
    original_jac=base_solver.get_moo_Jacobian_batch
    original_grad=torch.autograd.grad
    original_backward=torch.Tensor.backward
    original_cp=cp.Problem.solve
    original_lp=pmgda_solver.solvers.lp
    counts=dict(objective_jacobian_batches=0,objective_autograd_grad_calls=0,
        auxiliary_autograd_grad_calls=0,scalarized_backward_calls=0,cvxpy_lp_calls=0,cvxopt_lp_calls=0,
        core_weight_calls=0,preference_correction_calls=0,prediction_or_dominance_calls=0)
    stage=['other']; captured=[]

    def grad(*args,**kwargs):
        key='objective_autograd_grad_calls' if stage[0]=='jacobian' else 'auxiliary_autograd_grad_calls'
        counts[key]+=1
        return original_grad(*args,**kwargs)

    def jac(*args,**kwargs):
        counts['objective_jacobian_batches']+=1
        stage[0]='jacobian'
        try: return original_jac(*args,**kwargs)
        finally: stage[0]='other'

    def backward(self,*args,**kwargs):
        counts['scalarized_backward_calls']+=1
        return original_backward(self,*args,**kwargs)

    def cp_solve(self,*args,**kwargs):
        counts['cvxpy_lp_calls']+=1
        return original_cp(self,*args,**kwargs)

    def lp(*args,**kwargs):
        counts['cvxopt_lp_calls']+=1
        return original_lp(*args,**kwargs)

    def alpha(jacobian,losses,idx):
        value=original_alpha(jacobian,losses,idx)
        j=jacobian.detach().cpu().numpy(); y=losses.detach().cpu().numpy()
        coeff=value.detach().cpu().numpy()
        h,jhf=constraint_geometry(y,old['preferences'][idx],method)
        correction=(core.epo_lp_arr[idx].last_move=='bal' if method=='epo' else h>core.h_eps)
        counts['core_weight_calls']+=1
        counts['preference_correction_calls' if correction else 'prediction_or_dominance_calls']+=1
        captured.append(dict(index=idx,jacobian=j,alpha=coeff,constraint=h,
            constraint_gradient=jhf@j,raw_constraint_slope=float((jhf@j)@(-coeff@j)),correction=correction))
        return value

    if device=='cuda': torch.cuda.synchronize()
    started=time.perf_counter()
    with patch.object(base_solver,'get_moo_Jacobian_batch',jac),patch.object(torch.autograd,'grad',grad),\
         patch.object(torch.Tensor,'backward',backward),patch.object(cp.Problem,'solve',cp_solve),\
         patch.object(pmgda_solver.solvers,'lp',lp),patch.object(core,'get_alpha',alpha):
        result=solver.solve(torch.tensor(old['initial_x'],device=device,dtype=torch.float64))
    if device=='cuda': torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    trace_x,trace_y=np.asarray(problem.x),np.asarray(problem.y)
    np.testing.assert_allclose(trace_x,old['trace_x'],rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(trace_y,old['trace_y'],rtol=1e-10,atol=1e-12)
    n=config['particles']; steps=config['epochs']
    assert [r['index'] for r in captured]==list(range(n))*steps
    arrays={k:np.asarray([row[k] for row in captured]).reshape((steps,n)+np.asarray(captured[0][k]).shape)
            for k in captured[0] if k!='index'}
    preference_trace=[preference_ray_report(y,old['preferences']) for y in trace_y]
    arrays.update(trace_x=trace_x,trace_y=trace_y,preferences=old['preferences'],initial_x=old['initial_x'],
        perpendicular_trace=np.asarray([r['perpendicular_distance'] for r in preference_trace]),
        imbalance_trace=np.asarray([r['epo_imbalance'] for r in preference_trace]),
        angle_trace=np.asarray([r['angle_degrees'] for r in preference_trace]))
    htrace=arrays['imbalance_trace'] if method=='epo' else arrays['perpendicular_trace']
    correction=arrays['correction']
    actual_slope=np.sum(arrays['constraint_gradient']*np.diff(trace_x,axis=0),axis=-1)
    arrays['actual_constraint_directional_change']=actual_slope
    arrays['constraint_change']=np.diff(htrace,axis=0)
    targets=ray_front_targets(spec,old['preferences']); arrays['ray_front_targets']=targets
    counts.update(objective_batches=len(trace_x),point_evaluations=len(trace_x)*n)
    # Preserve measured evidence before checking accounting invariants.
    np.savez_compressed(folder/'arrays.npz',**arrays)
    dump(folder/'work_counts.json',counts)
    assert counts['objective_jacobian_batches']==steps and counts['objective_autograd_grad_calls']==steps*n*2
    assert counts['scalarized_backward_calls']==steps and counts['core_weight_calls']==steps*n
    assert counts['auxiliary_autograd_grad_calls']==(steps*n if method=='pmgda' else 0)
    assert counts['cvxpy_lp_calls']==(steps*n if method=='epo' else 0)
    # CVXPY's GLPK path calls cvxopt.solvers.lp internally: these counters are
    # nested API layers of one EPO LP, not two independent optimization solves.
    assert counts['cvxopt_lp_calls']==(counts['preference_correction_calls'] if method=='pmgda' else counts['cvxpy_lp_calls'])
    final=preference_trace[-1]
    record=dict(problem=spec['name'],seed=seed,method=method,status='completed',counts=counts,
        seconds_with_instrumentation=elapsed,trace_max_abs_error=float(np.max(np.abs(trace_x-old['trace_x']))),
        final_preference=final,coverage=coverage(trace_y[-1],targets),
        metrics=bench.metrics(trace_y[-1],bench.reference_front(spec,config['front_samples']),spec['hv_ref']),
        correction=dict(raw_positive_slope=int(((arrays['raw_constraint_slope']>1e-12)&correction).sum()),
            actual_positive_directional_change=int(((actual_slope>1e-12)&correction).sum()),
            actual_constraint_increases=int(((np.diff(htrace,axis=0)>1e-12)&correction).sum()),
            zero_projected_steps=int(((np.max(np.abs(np.diff(trace_x,axis=0)),axis=-1)==0)&correction).sum())),
        parent_arrays=str((parent/'arrays.npz').resolve()),parent_arrays_sha256=sha(parent/'arrays.npz'))
    record['stagnant_off_ray']=[]
    tolerance=1e-4 if method=='epo' else .01
    for idx in range(n):
        if htrace[-1,idx]>tolerance and np.array_equal(trace_x[-1,idx],trace_x[-2,idx]):
            final_x=trace_x[-1,idx]; gradient=arrays['constraint_gradient'][-1,idx]
            lower=problem.lbound+1e-5; upper=problem.ubound-1e-5
            record['stagnant_off_ray'].append(dict(particle=idx,preference=old['preferences'][idx].tolist(),
                final_x=final_x.tolist(),final_y=trace_y[-1,idx].tolist(),constraint=float(htrace[-1,idx]),
                constraint_gradient=gradient.tolist(),
                minimum_box_linear_constraint_change=float(np.minimum(gradient*(lower-final_x),gradient*(upper-final_x)).sum()),
                first_final_point_step=int(np.flatnonzero(np.all(trace_x[:,idx]==final_x,axis=1))[0]),
                feasible_front_ray_target=targets[idx].tolist()))
    dump(folder/'record.json',record)
    return record


def verify(output):
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status']=='completed'
    for rel,digest in manifest['files'].items(): assert sha(output/rel)==digest,rel
    protocol=json.loads((output/'protocol.json').read_text());config=protocol['baseline_protocol']
    records=json.loads((output/'results.json').read_text())
    assert {(r['problem'],r['method'],r['seed']) for r in records}=={(s['name'],m,seed) for s in config['problems'] for m in ('epo','pmgda') for seed in config['seeds']}
    assert len(records)==12
    for record in records:
        spec=next(s for s in config['problems'] if s['name']==record['problem'])
        folder=output/spec['name']/record['method']/f"seed-{record['seed']}"
        assert sha(Path(record['parent_arrays']))==record['parent_arrays_sha256']
        problem=bench.get_problem(spec['name'],n_var=spec['n_var'])
        with np.load(folder/'arrays.npz') as a,np.load(record['parent_arrays']) as parent:
            np.testing.assert_allclose(a['trace_x'],parent['trace_x'],rtol=1e-10,atol=1e-12)
            for t,(x,y) in enumerate(zip(a['trace_x'],a['trace_y'])):
                np.testing.assert_allclose(y,problem.evaluate(x),rtol=1e-10,atol=1e-12)
                pref=preference_ray_report(y,a['preferences'])
                for key,stored in [('perpendicular_distance','perpendicular_trace'),('epo_imbalance','imbalance_trace'),('angle_degrees','angle_trace')]:
                    np.testing.assert_allclose(pref[key],a[stored][t],atol=1e-12)
            assert record['final_preference']==pref
            targets=ray_front_targets(spec,a['preferences'])
            np.testing.assert_allclose(targets,a['ray_front_targets'],atol=1e-12)
            assert record['coverage']==coverage(a['trace_y'][-1],targets)
            h=a['imbalance_trace'] if record['method']=='epo' else a['perpendicular_trace']
            np.testing.assert_allclose(a['constraint'],h[:-1],atol=1e-12)
            direction=-np.einsum('tpm,tpmn->tpn',a['alpha'],a['jacobian'])
            np.testing.assert_allclose(np.sum(direction*a['constraint_gradient'],axis=-1),a['raw_constraint_slope'],atol=1e-10)
            np.testing.assert_allclose(np.sum(np.diff(a['trace_x'],axis=0)*a['constraint_gradient'],axis=-1),a['actual_constraint_directional_change'],atol=1e-12)
    return dict(runs=len(records),replay='passed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=Path('build/benchmarks/synthetic-dev-v1'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--verify',type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.verify: print(json.dumps(verify(args.verify)));return
    if args.output is None: parser.error('--output is required')
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    bench.verify_benchmark(args.baseline)
    config=json.loads((args.baseline/'protocol.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/'protocol.json',dict(purpose='development_preference_and_work_audit',baseline_protocol=config,
        baseline_manifest_sha256=sha(args.baseline/'manifest.json'),device=args.device,
        reporting='assigned positive rays; EPO KL <=1e-4; PMGDA perpendicular distance <=0.01; canonical analytic ray-front intersections',
        cost='measured objective batches, objective Jacobian reverse calls, auxiliary preference reverse calls, scalarized backward calls and LP solves; CVXPY/CVXOPT counters are nested for EPO, never added'))
    shutil.copy2(__file__,args.output/Path(__file__).name)
    package=Path(libmoon.__file__).parent
    with zipfile.ZipFile(args.output/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(package.rglob('*')):
            if p.suffix in ('.py','.json'): archive.write(p,'libmoon/'+p.relative_to(package).as_posix())
    manifest=dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),library=str(package),torch=torch.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,
        packages={d.metadata['Name']:d.version for d in metadata.distributions()})
    dump(args.output/'manifest.json',manifest)
    records=[]
    try:
        for spec in config['problems']:
            for method in ('epo','pmgda'):
                for seed in config['seeds']:
                    parent=args.baseline/spec['name']/method/f'seed-{seed}'
                    folder=args.output/spec['name']/method/f'seed-{seed}'
                    record=run_one(config,spec,seed,method,parent,folder,args.device)
                    records.append(record)
                    print(f"{spec['name']} {method} {seed}: {record['final_preference']['summary']}",flush=True)
        dump(args.output/'results.json',records); manifest['status']='completed'
    except Exception as error:
        manifest.update(status='failed',error=dict(type=type(error).__name__,message=str(error)))
        (args.output/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    finally:
        manifest['finished_at']=datetime.now(timezone.utc).isoformat()
        manifest['files']={p.relative_to(args.output).as_posix():sha(p) for p in sorted(args.output.rglob('*')) if p.is_file() and p.name!='manifest.json'}
        dump(args.output/'manifest.json',manifest)
    print(json.dumps(verify(args.output)))


if __name__=='__main__': main()
