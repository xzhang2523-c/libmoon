"""Frozen two-objective aggregation comparison, not end-to-end performance."""
from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
import json
import hashlib
import csv
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from libmoon.util.problems import get_problem
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda


def reference(j):
    delta=j[0]-j[1]
    denom=delta@delta
    weight=.5 if denom==0 else np.clip(-(j[1]@delta)/denom,0,1)
    return weight*j[0]+(1-weight)*j[1]


def main():
    out=ROOT/'benchmarks/torchjd-mgda'
    wheel=out/'artifacts/torchjd-0.17.0-py3-none-any.whl'
    digest=hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert digest=='5a330e3d6c553a2de1e36a8ea9eaf4b9914a76fad15b8913a6817cdca0159b77'
    sys.path.insert(0,str(wheel))
    from torchjd.aggregation import MGDA
    import torchjd
    assert str(wheel) in str(torchjd.__file__)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available(), 'This protocol requires an actual CUDA device'
    source=ROOT/'benchmarks/synthetic-suite'
    config=json.loads((source/'config.json').read_text())
    manifest=json.loads((source/'manifest-sha256.json').read_text())
    def verify():
        for name,h in manifest.items():
            assert hashlib.sha256((source/name).read_bytes()).hexdigest()==h
        for name,h in config['source_sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    verify()
    protocol=dict(torchjd='0.17.0',wheel_sha256=digest,epsilon=.001,max_iters=100,
        devices=['cpu','cuda'],dtypes=['float32','float64'],torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),reference='Independent float64 closed-form minimum norm on the segment',
        normalization='direction norm error / Jacobian Frobenius norm; squared norm gap / squared Frobenius norm',
        thresholds=dict(float32=1e-5,float64=1e-10),
        scope='Two objectives only. Per-matrix calls; no timings or quality rankings.',
        cases='All five seeds, initial/final MGDA gradients of four suite problems; zero padded to 30 columns. 100 random pairs and six special pairs at scales 1e-6,1,1e6.',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    matrices=[]; labels=[]
    for name,spec in config['problems'].items():
        for seed in config['seeds']:
            with np.load(source/'runs'/name/'grad_mgdaub'/f'seed-{seed}'/'arrays.npz') as data:
                for state in ['initial','x']:
                    x=torch.tensor(data[state],dtype=torch.float64,requires_grad=True)
                    y=get_problem(name,n_var=spec['n_var']).evaluate(x)
                    j=torch.stack([torch.autograd.grad(y[:,k].sum(),x,retain_graph=True)[0] for k in range(2)],dim=1).detach().numpy()
                    for index,item in enumerate(j):
                        padded=np.zeros((2,30));padded[:,:item.shape[1]]=item
                        matrices.append(padded);labels.append(f'{name}/seed-{seed}/{state}/{index}')
    rng=np.random.default_rng(71)
    fixtures=[(f'random-{i}',j) for i,j in enumerate(rng.normal(size=(100,2,30)))]
    unit=np.zeros(30);unit[0]=1
    fixtures += [('zero',np.zeros((2,30))),('equal',np.stack([unit,unit])),
        ('opposite',np.stack([unit,-unit])),('one-zero',np.stack([unit,unit*0])),
        ('parallel',np.stack([unit,2*unit])),('near-opposite',np.stack([unit,-unit+1e-6]))]
    for scale in [1e-6,1.,1e6]:
        for name,j in fixtures:
            matrices.append(scale*j);labels.append(f'fixture/{name}/scale-{scale}')
    matrices=np.asarray(matrices)
    saved=dict(jacobians=matrices,labels=np.asarray(labels));rows=[];summaries=[]
    for device in protocol['devices']:
        for dtype in protocol['dtypes']:
            kind=getattr(torch,dtype); aggregator=MGDA(epsilon=.001,max_iters=100)
            outputs={key:[] for key in ['libmoon','torchjd','reference']}
            for label,item in zip(labels,matrices):
                j=torch.tensor(item,dtype=kind,device=device)
                # Reference uses the exact values rounded to the tested input dtype.
                original=j.detach().cpu().numpy().astype(np.float64)
                expected=reference(original)
                lib=(solve_mgda(j)@j).detach().cpu().numpy().astype(np.float64)
                ext=aggregator(j).detach().cpu().numpy().astype(np.float64)
                assert np.isfinite(lib).all() and np.isfinite(ext).all()
                scale=max(float(np.linalg.norm(original)),1e-30)
                for method,value in [('libmoon',lib),('torchjd',ext)]:
                    rows.append(dict(case=label,device=device,dtype=dtype,method=method,
                        normalized_direction_error=float(np.linalg.norm(value-expected)/scale),
                        normalized_objective_gap=float((value@value-expected@expected)/scale**2)))
                    outputs[method].append(value)
                outputs['reference'].append(expected)
            for key,value in outputs.items():saved[f'{device}_{dtype}_{key}']=np.asarray(value)
            for method in ['libmoon','torchjd']:
                group=[r for r in rows if r['device']==device and r['dtype']==dtype and r['method']==method]
                threshold=protocol['thresholds'][dtype]
                summary=dict(device=device,dtype=dtype,method=method,cases=len(group),
                    max_direction_error=max(r['normalized_direction_error'] for r in group),
                    max_abs_objective_gap=max(abs(r['normalized_objective_gap']) for r in group),
                    above_threshold=sum(r['normalized_direction_error']>threshold for r in group))
                summaries.append(summary);print(json.dumps(summary),flush=True)
    verify()
    np.savez_compressed(out/'arrays.npz',**saved)
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'audit.json').write_text(json.dumps(dict(summary=summaries,finite_outputs=True,
        original_evidence_unchanged=True,case_count=len(matrices),
        note='Threshold exceedances are retained, not suppressed; no multiobjective>2 or performance claim.'),indent=2)+'\n')


if __name__=='__main__':
    main()
