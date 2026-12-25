"""Check saved cross-software outputs and summarize the finite CPU measurements."""
from pathlib import Path
import json
import statistics
import numpy as np
import torch

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,required=True)
parser.add_argument('--report',type=Path,required=True)
args=parser.parse_args()
root=args.input.resolve()


def exact(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):
        return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return type(a) is type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return type(a) is type(b) and a==b


def difference(a,b):
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and a.shape==b.shape
        torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
        return float((a-b).abs().max()) if a.numel() else 0.
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max((difference(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        return max((difference(x,y) for x,y in zip(a,b)),default=0.)
    if isinstance(a,(float,int)):
        np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-6)
        return abs(float(a)-float(b))
    assert a==b
    return 0.


all_records=[]
cross=[]
summary=[]
for group in ('hv1','hv2','qlogehvi','gpils'):
    for seed in range(3):
        left=root/f'{group}-libmoon-seed{seed}'
        right=root/f'{group}-upstream-seed{seed}'
        for path in (left,right):
            r=json.loads((path/'RESULT.json').read_text())
            c=json.loads((path/'RECOVERY.json').read_text())
            assert r['status']==c['status']=='PASS' and c['exact']
            if r.get('pools') is not None:
                assert all(p['num_threads']==1 for p in r['pools'])
            assert all(p['num_threads']==1 for p in c['pools'])
            all_records.append(dict(primary=r,recovery=c,path=str(path)))
        if group in ('hv1','hv2'):
            a=torch.load(left/'initial.pt',weights_only=True)
            b=torch.load(right/'initial.pt',weights_only=True)
            assert exact(a,b)
            a=torch.load(left/'numerical.pt',weights_only=False)
            b=torch.load(right/'numerical.pt',weights_only=False)
            delta=difference(a,b)
            p,q=np.load(left/'predictions.npz'),np.load(right/'predictions.npz')
            np.testing.assert_allclose(p['x'],q['x'],rtol=1e-6,atol=1e-6)
            np.testing.assert_allclose(p['y'],q['y'],rtol=1e-6,atol=1e-6)
            cross.append(dict(group=group,seed=seed,paired_initial_exact=True,
                numerical_exact=exact(a,b),parameter_optimizer_loss_max_abs=delta,
                decision_max_abs=float(np.max(np.abs(p['x']-q['x']))),
                objective_max_abs=float(np.max(np.abs(p['y']-q['y']))),within_1e_6=True))
        elif group=='qlogehvi':
            a,b=np.load(left/'observations.npz'),np.load(right/'observations.npz')
            assert np.array_equal(a['x'],b['x']) and np.array_equal(a['y'],b['y'])
            cross.append(dict(group=group,seed=seed,all_observations_exact=True,query_candidates_exact=True,
                              initial_observations=8,new_queries_each_side=4))
        else:
            assert exact(torch.load(left/'initial.pt',weights_only=True),torch.load(right/'initial.pt',weights_only=True))
            a,b=torch.load(left/'numerical.pt',weights_only=False),torch.load(right/'numerical.pt',weights_only=False)
            assert exact(a,b), f'Native GPI-LS and wrapper differ at seed{seed}'
            cross.append(dict(group=group,seed=seed,paired_initial_exact=True,
                              all_saved_numerical_fields_exact=True,interactions=a['ledger']))
    for side in ('libmoon','upstream'):
        records=[r['primary'] for r in all_records if r['primary']['group']==group and r['primary']['side']==side]
        row=dict(group=group,side=side,repetitions=len(records))
        for key in ('compute_seconds','end_to_end_seconds','save_seconds','init_seconds',
                    'checkpoint_bytes','process_peak_rss_kib'):
            values=[r[key] for r in records if r.get(key) is not None]
            if values:
                row[key]=dict(median=statistics.median(values),min=min(values),max=max(values),n=len(values))
        summary.append(row)
cost=dict(PSL_primary_updates=384,PSL_recovery_control_updates=192,
          PSL_primary_objective_vectors=12288,PSL_recovery_control_objective_vectors=6144,
          PSL_independent_evaluation_vectors=240,MOBO_shared_initial_vectors=8,
          MOBO_new_primary_queries=sum(r['primary'].get('new_queries',0) for r in all_records),
          MOBO_new_recovery_control_queries=sum(r['recovery'].get('control_queries',0) for r in all_records))
for role in ('primary','recovery'):
    items=[r[role] for r in all_records if r['primary']['group']=='gpils']
    key='interactions' if role=='primary' else 'control_interactions'
    cost['MORL_'+role+'_interactions']={phase:sum(v[key][phase] for v in items) for phase in
        ('training_interactions','selection_interactions','final_evaluation_interactions','total_interactions')}
out=dict(status='PASS',groups=3,methods=4,paired_seeds=3,primary_workers=24,
         fresh_process_recovery_workers=24,cross_software_checks=cross,
         summary=summary,cost=cost,records=all_records,
         scope='finite engineering comparison; no solver-quality or completed formal-training claim',
         original_native_defaults_held_separate=True)
args.report.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='records'},indent=2))
