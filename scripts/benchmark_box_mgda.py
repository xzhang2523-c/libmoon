"""Paired, untuned box-MGDA development study; preserve every trial and failure.

Run with an installed wheel using -I; --verify replays saved evidence without
optimization. Initial step 0.01 is a same-number control, 1 is the new default.
Neither is an Adam-equivalent step, and line search uses extra objective calls.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shutil
import time
import traceback
import zipfile

import numpy as np
import torch
import libmoon
from libmoon import benchmark as bench
from libmoon.solver.gradient.methods import BoxMGDASolver


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def verify(output):
    protocol=json.loads((output/'protocol.json').read_text())
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status'] in ('completed','completed_with_failures')
    for relative,digest in manifest['files'].items():
        assert sha(output/relative)==digest,relative
    config=protocol['baseline_protocol']
    records=json.loads((output/'results.json').read_text())
    expected={(s['name'],seed,str(step)) for s in config['problems'] for seed in config['seeds']
              for step in protocol['initial_steps']}
    assert len(records)==len(expected)
    assert {(r['problem'],r['seed'],str(r['initial_step'])) for r in records}==expected
    for r in records:
        folder=output/r['folder']
        spec=next(s for s in config['problems'] if s['name']==r['problem'])
        problem=bench.get_problem(spec['name'],n_var=spec['n_var'])
        with np.load(folder/'arrays.npz') as a:
            initial,_=bench.initial_state(config,spec,r['seed'])
            np.testing.assert_array_equal(a['initial_x'],initial)
            assert r['objective_batches']==len(a['evaluated_x'])
            assert r['point_evaluations']==len(a['evaluated_x'])*len(initial)
            # Includes rejected line-search trials, not just accepted states.
            for x,y in zip(a['evaluated_x'],a['evaluated_y']):
                np.testing.assert_allclose(y,problem.evaluate(x),rtol=1e-10,atol=1e-12)
            assert np.all(a['evaluated_x']>=problem.lbound+protocol['solver']['bound_margin'])
            assert np.all(a['evaluated_x']<=problem.ubound-protocol['solver']['bound_margin'])
            if r['status']!='completed':
                assert r['error'] is not None and r['final'] is None
                continue
            xs,ys=a['x_history'],a['y_history']
            assert len(xs)==len(ys)==r['n_iter']+1
            np.testing.assert_array_equal(xs[0],initial)
            np.testing.assert_array_equal(xs[-1],a['x'])
            np.testing.assert_array_equal(ys[-1],a['y'])
            for x,y in zip(xs,ys):
                np.testing.assert_allclose(y,problem.evaluate(x),rtol=1e-10,atol=1e-12)
            assert np.all(np.diff(ys,axis=0)<=0)
            np.testing.assert_allclose(xs[1:],xs[:-1]+a['step_sizes'][:,:,None]*a['directions'],atol=1e-12)
            rhs=ys[:-1]+protocol['solver']['armijo']*a['step_sizes'][:,:,None]*a['directional_derivatives']
            assert np.all(ys[1:]<=rhs+1e-12)
            front=bench.reference_front(spec,config['front_samples'])
            # Initial reporting was evaluated through NumPy; CUDA evaluation of
            # the same x can differ by a few ulps. Verify both with their contracts.
            np.testing.assert_allclose(ys[0],problem.evaluate(initial),rtol=1e-10,atol=1e-12)
            assert r['initial']==bench.metrics(problem.evaluate(initial),front,spec['hv_ref'])
            assert r['final']==bench.metrics(ys[-1],front,spec['hv_ref'])
            assert np.all(np.diff([bench.hv_2d(y,spec['hv_ref']) for y in ys])>=-1e-12)
            # Independently reconstruct each accepted Jacobian using CPU autograd.
            from libmoon.util.gradient import get_moo_Jacobian_batch
            from libmoon.solver.gradient.methods.box_mgda_solver import box_mgda_direction
            for t in range(r['n_iter']):
                var=torch.tensor(xs[t],dtype=torch.float64,requires_grad=True)
                jac=get_moo_Jacobian_batch(var,problem.evaluate(var),2).detach().numpy()
                slopes=np.einsum('pmn,pn->pm',jac,a['directions'][t])
                np.testing.assert_allclose(slopes,a['directional_derivatives'][t],rtol=1e-9,atol=1e-12)
                d=a['directions'][t]
                q=np.einsum('pm,pmn->pn',a['weights'][t],jac)
                dual_d=np.clip(-q,problem.lbound+protocol['solver']['bound_margin']-xs[t],
                               problem.ubound-protocol['solver']['bound_margin']-xs[t])
                # Inactive directions are explicitly zeroed by stationarity_tol.
                np.testing.assert_allclose(d,dual_d,atol=protocol['solver']['stationarity_tol']*1.01)
                primal=.5*np.sum(dual_d**2,axis=1)+np.einsum('pmn,pn->pm',jac,dual_d).max(axis=1)
                dual=.5*np.sum(dual_d**2,axis=1)+np.sum(q*dual_d,axis=1)
                np.testing.assert_allclose(a['dual_gaps'][t],primal-dual,atol=1e-11)
            final=torch.tensor(a['x'],dtype=torch.float64,requires_grad=True)
            jac=get_moo_Jacobian_batch(final,problem.evaluate(final),2).detach()
            d,_,gap=box_mgda_direction(jac,final.detach(),problem.lbound+protocol['solver']['bound_margin'],
                                      problem.ubound-protocol['solver']['bound_margin'])
            np.testing.assert_allclose(a['stationarity_norm'],d.norm(dim=1).numpy(),atol=1e-10)
            np.testing.assert_allclose(a['final_dual_gap'],gap.numpy(),atol=1e-11)
            assert r['n_iter']<=config['epochs']
            if r['stop_reason']=='stationarity_tolerance':
                assert a['stationarity_norm'].max()<=protocol['solver']['stationarity_tol']
    return dict(runs=len(records),failed=sum(r['status']!='completed' for r in records),replay='passed')


def run(baseline,output,device):
    bench.verify_benchmark(baseline)
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no implicit CPU fallback')
    config=json.loads((baseline/'protocol.json').read_text())
    settings=dict(stationarity_tol=1e-6,armijo=1e-4,backtrack=.5,max_backtracks=40,bound_margin=1e-5)
    protocol=dict(purpose='development_box_mgda',baseline=str(baseline.resolve()),
        baseline_manifest_sha256=sha(baseline/'manifest.json'),baseline_protocol=config,
        initial_steps=[.01,1.],solver=settings,device=device,
        budget=f"at most {config['epochs']} accepted updates; early stop only on feasible-direction norm; all evaluations counted",
        comparison='current legacy MGDA+Adam versus two-objective box steepest descent+Armijo; not a paper ranking')
    output.mkdir(parents=True,exist_ok=False)
    dump(output/'protocol.json',protocol)
    shutil.copy2(__file__,output/'benchmark_box_mgda.py')
    package=Path(libmoon.__file__).parent
    with zipfile.ZipFile(output/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(package.rglob('*')):
            if p.suffix in ('.py','.json'): archive.write(p,'libmoon/'+p.relative_to(package).as_posix())
    manifest=dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),
        library=str(package),torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
        packages={d.metadata['Name']:d.version for d in metadata.distributions()})
    dump(output/'manifest.json',manifest)
    records=[]
    for spec in config['problems']:
        for seed in config['seeds']:
            for step in protocol['initial_steps']:
                folder=output/spec['name']/f'seed-{seed}'/f'step-{step}'
                folder.mkdir(parents=True)
                problem=bench.RecordedProblem(bench.get_problem(spec['name'],n_var=spec['n_var']))
                initial,_=bench.initial_state(config,spec,seed)
                frozen=np.load(baseline/spec['name']/'mgda'/f'seed-{seed}'/'arrays.npz')
                np.testing.assert_array_equal(initial,frozen['initial_x'])
                front=bench.reference_front(spec,config['front_samples'])
                record=dict(problem=spec['name'],seed=seed,initial_step=step,folder=folder.relative_to(output).as_posix(),
                    status='failed',error=None,final=None,
                    initial=bench.metrics(problem.problem.evaluate(initial),front,spec['hv_ref']))
                arrays=dict(initial_x=initial)
                if device=='cuda': torch.cuda.synchronize()
                start=time.perf_counter()
                try:
                    result=BoxMGDASolver(problem,step_size=step,n_epoch=config['epochs'],**settings).solve(
                        torch.tensor(initial,device=device,dtype=torch.float64))
                    if device=='cuda': torch.cuda.synchronize()
                    record.update(status='completed',n_iter=result['n_iter'],stop_reason=result['stop_reason'],
                        final=bench.metrics(result['y'],front,spec['hv_ref']),
                        max_stationarity_norm=float(result['stationarity_norm'].max()),
                        stationary_particles=int((result['stationarity_norm']<=settings['stationarity_tol']).sum()),
                        max_dual_gap=float(max(result['final_dual_gap'].max(),result['dual_gaps'].max(initial=0))))
                    arrays.update({k:v for k,v in result.items() if isinstance(v,np.ndarray)})
                    assert result['objective_batches']==len(problem.x)
                except Exception as error:
                    record.update(status='failed',final=None,error=dict(type=type(error).__name__,message=str(error)))
                    (folder/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                record.update(seconds_with_recording=time.perf_counter()-start,
                              objective_batches=len(problem.x),point_evaluations=len(problem.x)*config['particles'])
                arrays.update(evaluated_x=np.asarray(problem.x),evaluated_y=np.asarray(problem.y))
                np.savez_compressed(folder/'arrays.npz',**arrays)
                dump(folder/'record.json',record)
                records.append(record)
                print(f"{spec['name']} seed={seed} step={step}: {record['status']} {record['final']}",flush=True)
    dump(output/'results.json',records)
    manifest.update(status='completed_with_failures' if any(r['status']!='completed' for r in records) else 'completed',
                    finished_at=datetime.now(timezone.utc).isoformat())
    manifest['files']={p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*'))
                       if p.is_file() and p.name!='manifest.json'}
    dump(output/'manifest.json',manifest)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=Path('build/benchmarks/synthetic-dev-v1'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--verify',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.verify:
        print(json.dumps(verify(args.verify))); return
    if args.output is None: parser.error('--output is required')
    records=run(args.baseline,args.output,args.device)
    print(json.dumps(verify(args.output)))
    if any(r['status']!='completed' for r in records): raise SystemExit(1)


if __name__=='__main__':
    main()
