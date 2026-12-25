"""Audit-only postprocessing study on frozen legacy-MGDA and Box-MGDA endpoints.

Parent computation is reused exactly, with costs reported separately and summed.
This adds up to 50 refinement steps; it is not an equal-budget algorithm ranking.
"""
import argparse
from datetime import datetime,timezone
import hashlib
from importlib import metadata,util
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
from libmoon.solver.gradient.methods import DominanceRefiner


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,value): path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def verify(output):
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status'] in ('completed','completed_with_failures')
    for rel,digest in manifest['files'].items(): assert sha(output/rel)==digest,rel
    protocol=json.loads((output/'protocol.json').read_text())
    records=json.loads((output/'results.json').read_text())
    config=protocol['baseline_protocol']; cfg=protocol['refiner']
    expected={(s['name'],seed,parent) for s in config['problems'] for seed in config['seeds']
              for parent in ('legacy_mgda','box_mgda_step_1')}
    assert len(records)==len(expected)
    assert {(r['problem'],r['seed'],r['parent']) for r in records}==expected
    for r in records:
        spec=next(s for s in config['problems'] if s['name']==r['problem'])
        problem=bench.get_problem(spec['name'],n_var=spec['n_var'])
        front=bench.reference_front(spec,config['front_samples'])
        assert sha(Path(r['parent_array_path']))==r['parent_array_sha256']
        with np.load(output/r['folder']/'arrays.npz') as a, np.load(r['parent_array_path']) as parent:
            endpoint=parent['final_x'] if r['parent']=='legacy_mgda' else parent['x']
            np.testing.assert_array_equal(a['initial_x'],endpoint)
            for x,y in zip(a['evaluated_x'],a['evaluated_y']):
                np.testing.assert_allclose(y,problem.evaluate(x),rtol=1e-10,atol=1e-12)
            assert r['refinement_objective_batches']==len(a['evaluated_x'])
            assert r['total_objective_batches']==r['parent_objective_batches']+r['refinement_objective_batches']
            assert np.all(a['evaluated_x']>=problem.lbound+cfg['bound_margin'])
            assert np.all(a['evaluated_x']<=problem.ubound-cfg['bound_margin'])
            if r['status']!='completed':
                assert r['final'] is None and r['error'] is not None
                continue
            xs,ys=a['x_history'],a['y_history']
            assert len(xs)==len(ys)==r['n_iter']+1
            np.testing.assert_array_equal(xs[0],endpoint)
            np.testing.assert_array_equal(xs[-1],a['x'])
            np.testing.assert_array_equal(ys[-1],a['y'])
            assert np.all(np.diff(ys,axis=0)<=0)
            assert r['initial']==bench.metrics(problem.evaluate(endpoint),front,spec['hv_ref'])
            assert r['final']==bench.metrics(a['y'],front,spec['hv_ref'])
            assert np.all(np.diff([bench.hv_2d(y,spec['hv_ref']) for y in ys])>=-1e-12)
            from libmoon.util.gradient import get_moo_Jacobian_batch
            for t in range(r['n_iter']):
                x=torch.tensor(xs[t],dtype=torch.float64,requires_grad=True)
                jac=get_moo_Jacobian_batch(x,problem.evaluate(x),2).detach().numpy()
                for p,target in enumerate(a['targets'][t]):
                    if target<0:
                        np.testing.assert_array_equal(xs[t+1,p],xs[t,p]); continue
                    other=1-target; d=a['directions'][t,p]; lam=a['multipliers'][t,p]
                    assert lam>=0
                    slopes=jac[p]@d
                    np.testing.assert_allclose(slopes,a['slopes'][t,p],rtol=1e-9,atol=1e-12)
                    assert slopes[other]<=1e-12 and slopes[target]<0
                    projected=np.clip(-jac[p,target]-lam*jac[p,other],
                        problem.lbound+cfg['bound_margin']-xs[t,p],problem.ubound-cfg['bound_margin']-xs[t,p])
                    np.testing.assert_allclose(d,projected,atol=1e-11)
                    np.testing.assert_allclose(a['dual_gaps'][t,p],-lam*slopes[other],atol=1e-10)
                    step=a['step_sizes'][t,p]
                    np.testing.assert_allclose(xs[t+1,p],np.clip(xs[t,p]+step*d,
                        problem.lbound+cfg['bound_margin'],problem.ubound-cfg['bound_margin']),atol=1e-12)
                    assert ys[t+1,p,target]<=ys[t,p,target]+cfg['armijo']*step*slopes[target]+1e-12
                    assert ys[t,p,target]-ys[t+1,p,target]>cfg['improvement_tol']*max(1,abs(ys[t,p,target]))
            for x,y in zip(xs,ys): np.testing.assert_allclose(y,problem.evaluate(x),rtol=1e-10,atol=1e-12)
    return dict(runs=len(records),failed=sum(r['status']!='completed' for r in records),replay='passed')


def run(baseline,box,output,device):
    bench.verify_benchmark(baseline)
    spec=util.spec_from_file_location('box_study',Path(__file__).with_name('benchmark_box_mgda.py'))
    box_study=util.module_from_spec(spec); spec.loader.exec_module(box_study)
    box_study.verify(box)
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    config=json.loads((baseline/'protocol.json').read_text())
    cfg=dict(n_epoch=50,step_size=1.,direction_tol=1e-6,improvement_tol=1e-12,
             armijo=1e-4,backtrack=.5,max_backtracks=30,bound_margin=1e-5)
    protocol=dict(purpose='development_dominance_refinement',baseline_protocol=config,refiner=cfg,
        device=device,parents={str(p.resolve()):sha(p/'manifest.json') for p in (baseline,box)},
        comparison='frozen endpoints before versus after additional refinement; no equal-budget ranking')
    output.mkdir(parents=True,exist_ok=False)
    dump(output/'protocol.json',protocol); shutil.copy2(__file__,output/Path(__file__).name)
    package=Path(libmoon.__file__).parent
    with zipfile.ZipFile(output/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(package.rglob('*')):
            if p.suffix in ('.py','.json'): archive.write(p,'libmoon/'+p.relative_to(package).as_posix())
    manifest=dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),library=str(package),
        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
        packages={d.metadata['Name']:d.version for d in metadata.distributions()})
    dump(output/'manifest.json',manifest)
    records=[]
    for spec in config['problems']:
        for seed in config['seeds']:
            for parent in ('legacy_mgda','box_mgda_step_1'):
                origin=(baseline/spec['name']/'mgda'/f'seed-{seed}' if parent=='legacy_mgda'
                        else box/spec['name']/f'seed-{seed}'/'step-1.0')
                parent_record=json.loads((origin/'record.json').read_text())
                parent_data=np.load(origin/'arrays.npz')
                initial=parent_data['final_x'] if parent=='legacy_mgda' else parent_data['x']
                folder=output/spec['name']/f'seed-{seed}'/parent; folder.mkdir(parents=True)
                problem=bench.RecordedProblem(bench.get_problem(spec['name'],n_var=spec['n_var']))
                front=bench.reference_front(spec,config['front_samples'])
                record=dict(problem=spec['name'],seed=seed,parent=parent,folder=folder.relative_to(output).as_posix(),
                    status='failed',error=None,final=None,parent_array_path=str((origin/'arrays.npz').resolve()),
                    parent_array_sha256=sha(origin/'arrays.npz'),parent_objective_batches=parent_record['objective_batches'],
                    initial=bench.metrics(problem.problem.evaluate(initial),front,spec['hv_ref']))
                arrays=dict(initial_x=initial)
                if device=='cuda': torch.cuda.synchronize()
                started=time.perf_counter()
                try:
                    result=DominanceRefiner(problem,**cfg).solve(torch.tensor(initial,device=device,dtype=torch.float64))
                    if device=='cuda': torch.cuda.synchronize()
                    assert result['objective_batches']==len(problem.x)
                    arrays.update({k:v for k,v in result.items() if isinstance(v,np.ndarray)})
                    record.update(status='completed',final=bench.metrics(result['y'],front,spec['hv_ref']),
                        n_iter=result['n_iter'],stop_reason=result['stop_reason'],particle_status=result['particle_status'],
                        improved_particles=int(np.any(result['y']<result['y_history'][0],axis=1).sum()))
                except Exception as error:
                    record.update(status='failed',final=None,error=dict(type=type(error).__name__,message=str(error)))
                    (folder/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                record.update(seconds_with_recording=time.perf_counter()-started,
                    refinement_objective_batches=len(problem.x),total_objective_batches=parent_record['objective_batches']+len(problem.x))
                arrays.update(evaluated_x=np.asarray(problem.x),evaluated_y=np.asarray(problem.y))
                np.savez_compressed(folder/'arrays.npz',**arrays); dump(folder/'record.json',record); records.append(record)
                print(f"{spec['name']} seed={seed} {parent}: {record['status']} {record['final']}",flush=True)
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
    parser.add_argument('--box',type=Path,default=Path('build/benchmarks/box-mgda-v1'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--verify',type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=parser.parse_args(); torch.set_num_threads(1)
    if args.verify: print(json.dumps(verify(args.verify))); return
    if args.output is None: parser.error('--output is required')
    records=run(args.baseline,args.box,args.output,args.device)
    print(json.dumps(verify(args.output)))
    if any(r['status']!='completed' for r in records): raise SystemExit(1)


if __name__=='__main__': main()
