"""Six-path cost calibration; seed 7 is not a development/evaluation seed."""
from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
import json
import hashlib
import time
import traceback
import numpy as np
import torch
import pymoo

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluation_costs import CostAudit,run_nsga2
from scripts.benchmark_vlmop1 import make_gradient,seed_everything,write_json
from scripts.synthetic_suite import objectives
from libmoon.util.problems import get_problem


def main():
    out=ROOT/'benchmarks/evaluation-cost-calibration'
    assert torch.cuda.is_available()
    assert pymoo.__version__=='0.6.2'
    protocol=dict(problem='ZDT1',n_var=10,solutions=16,steps=100,seed=7,point_budget=1616,
        dtype='float64',native_device='cuda',nsga_device='cpu',learning_rate=.01,
        preference_margin=.05,initialization_margin=.05,history_timing='pre_update',
        role='Cost calibration with audit overhead; no final-seed quality or performance ranking',
        torch=torch.__version__,pymoo=pymoo.__version__,gpu=torch.cuda.get_device_name(0),
        source_sha256={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in list((ROOT/'libmoon').rglob('*.py'))+[Path(__file__),ROOT/'scripts/evaluation_costs.py']})
    write_json(out/'protocol.json',protocol)
    initial=np.random.default_rng(7).uniform(.05,.95,(16,10))
    preference=np.linspace(.05,.95,16);prefs=np.column_stack([preference,1-preference])
    results=[]
    for method in ['ls','tche','mgdaub','epo','pmgda','nsga2']:
        seed_everything(7)
        problem=get_problem('ZDT1',n_var=10)
        record=dict(method=method,device='cpu' if method=='nsga2' else 'cuda')
        folder=out/method;folder.mkdir(parents=True,exist_ok=True)
        audit=CostAudit(problem,1616)
        tick=time.perf_counter()
        try:
            with audit:
                if method=='nsga2':result=run_nsga2(problem,initial,7,1616)
                else:
                    solver=make_gradient('grad_'+method,problem,torch.tensor(prefs,device='cuda',dtype=torch.float64),
                        dict(steps=100,gradient_lr=.01),folder)
                    solver.history_timing='pre_update'
                    result=solver.solve(torch.tensor(initial,device='cuda',dtype=torch.float64))
                    assert result['n_iter']==100
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-tick
            np.testing.assert_allclose(result['y'],objectives('ZDT1',result['x']),rtol=1e-12,atol=1e-12)
            np.testing.assert_array_equal(audit.evaluations[0]['x'],initial)
            assert audit.points==1616
            x=np.concatenate([e['x'] for e in audit.evaluations])
            y=np.concatenate([e['y'] for e in audit.evaluations])
            np.testing.assert_allclose(y,objectives('ZDT1',x),rtol=1e-12,atol=1e-12)
            np.savez_compressed(folder/'arrays.npz',initial=initial,prefs=prefs,x=result['x'],y=result['y'],
                evaluated_x=x,evaluated_y=y,batch_rows=np.asarray([len(e['x']) for e in audit.evaluations]))
            record.update(status='ok',counts=audit.summary(),audit_elapsed_seconds=elapsed)
        except Exception as exc:
            record.update(status='failed',error_type=type(exc).__name__,error=str(exc),counts=audit.summary())
            (folder/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
            if audit.evaluations:
                np.savez_compressed(folder/'prefix.npz',x=np.concatenate([e['x'] for e in audit.evaluations]),
                                    y=np.concatenate([e['y'] for e in audit.evaluations]))
        write_json(folder/'events.json',audit.events)
        write_json(folder/'result.json',record)
        results.append(record);print(json.dumps(record),flush=True)
    write_json(out/'audit.json',dict(results=results,successful=sum(r['status']=='ok' for r in results),
        expected=6,final_evaluation_seeds_executed=False))


if __name__=='__main__':
    main()
