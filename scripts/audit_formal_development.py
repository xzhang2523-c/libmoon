"""Read frozen development records, verify evidence, and independently select only a full grid."""
from pathlib import Path
import sys
import argparse
import hashlib
import json
import zipfile
import itertools
import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.formal_metrics import reference_front,select_development
from scripts.synthetic_suite import objectives
from scripts.audit_cost_events import verify_costs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-incomplete',action='store_true')
    args=parser.parse_args()
    out=ROOT/'benchmarks/formal-synthetic-development'
    p=json.loads((out/'protocol.json').read_text());s=p['synthetic']
    digest=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
    with zipfile.ZipFile(out/'source.zip') as archive:
        for name,h in p['source_sha256'].items():assert hashlib.sha256(archive.read(name)).hexdigest()==h
        assert hashlib.sha256(archive.read('design/evaluation_protocol.json')).hexdigest()==p['design_sha256']
    tasks={t['id']:t for t in s['development_tasks']}
    expected=set(itertools.product(tasks,[m['id'] for m in s['methods']],s['development_seeds'],s['learning_rates']))
    records=[];seen=set();checked_rows=0;checked_trees=0
    for path in sorted((out/'runs').glob('*/result.json')):
        r=json.loads(path.read_text())
        key=r['task'],r['method'],r['seed'],r['learning_rate']
        assert key in expected and key not in seen;seen.add(key)
        assert r['protocol_digest']==digest and r['phase']=='development'
        assert r['device']=='cuda' and r['dtype']=='float64'
        fields={k:r[k] for k in ['phase','task','method','seed','learning_rate','protocol_digest']}
        identity=hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()[:24]
        assert r['run_id']==path.parent.name==identity and r['attempt']==1
        required={'events.json','arrays.npz'} if r['status']=='completed' else {'events.json','error.log'}
        assert required<=set(r['artifacts'])
        assert all(Path(name).name==name for name in r['artifacts'])
        for name,h in r['artifacts'].items():assert hashlib.sha256((path.parent/name).read_bytes()).hexdigest()==h
        records.append(r)
        if r['status']!='completed':
            assert r['error'] and (path.parent/'error.log').is_file()
            continue
        task=tasks[r['task']];size=s['particles'];steps=s['updates']
        ref=reference_front(task['name'],s['front_samples'])
        np.testing.assert_array_equal(ref,np.load(out/f"{task['id']}-reference.npy"))
        with np.load(path.parent/'arrays.npz') as data:
            x,y=data['x'],data['y'];all_x,all_y=data['evaluated_x'],data['evaluated_y']
            assert x.shape==(size,task['n_var']) and all_x.shape==(size*(steps+1),task['n_var'])
            lo=-1 if task['name']=='VLMOP2' else 0;hi=1
            initial=np.random.default_rng(r['seed']).uniform(lo+.05*(hi-lo),hi-.05*(hi-lo),(size,task['n_var']))
            np.testing.assert_array_equal(data['initial'],initial)
            np.testing.assert_array_equal(all_x[:size],initial)
            w=np.linspace(.05,.95,size)
            np.testing.assert_array_equal(data['preferences'],np.column_stack([w,1-w]))
            assert (all_x>=lo).all() and (all_x<=hi).all()
            np.testing.assert_array_equal(all_x[-size:],x)
            np.testing.assert_array_equal(all_y[-size:],y)
            np.testing.assert_allclose(all_y,objectives(task['name'],all_x),rtol=1e-10,atol=1e-12)
            np.testing.assert_allclose(HV(ref_point=np.array(task['hv_ref']))(y),r['metrics']['hv'],rtol=1e-10,atol=1e-12)
            np.testing.assert_allclose(IGDPlus(ref)(y),r['metrics']['igd_plus'],rtol=1e-10,atol=1e-12)
            nd=NonDominatedSorting().do(y,only_non_dominated_front=True)
            assert r['metrics']['nondominated_unique']==len(np.unique(y[nd],axis=0))
            np.testing.assert_allclose(r['metrics']['nondominated_fraction'],len(nd)/len(y),atol=1e-12)
            assert r['metrics']['outside_hv_reference']==int(np.any(y>np.asarray(task['hv_ref']),axis=1).sum())
            assert int(data['batch_rows'].sum())==r['counts']['objective_points']==size*(steps+1)
            np.testing.assert_array_equal(data['batch_rows'],np.full(steps+1,size))
            assert r['completed_updates']==steps and r['stop_reason']=='max_epochs'
            expected_ray='not_applicable'
            if r['method'] in ['epo','pmgda']:
                expected_ray='undefined_objective_domain' if np.any(y<0) or np.any(np.max(y,axis=1)==0) else 'reported'
            assert r['metrics']['ray_status']==expected_ray
            if expected_ray!='reported':assert r['metrics']['ray'] is None
            if r['method'] in ['epo','pmgda'] and r['metrics']['ray_status']=='reported':
                pref=data['preferences'];unit=pref/np.linalg.norm(pref,axis=1)[:,None]
                projection=(y*unit).sum(1)
                distance=np.linalg.norm(y-projection[:,None]*unit,axis=1)
                ray=r['metrics']['ray']
                np.testing.assert_allclose(distance,ray['perpendicular_distance'],atol=1e-12)
                np.testing.assert_allclose(np.degrees(np.arctan2(distance,projection)),ray['angle_degrees'],atol=1e-10)
                q=y/pref;q=q/q.sum(1)[:,None];terms=np.zeros_like(q)
                mask=q>0;terms[mask]=q[mask]*np.log(2*q[mask])
                np.testing.assert_allclose(np.maximum(terms.sum(1),0),ray['epo_imbalance'],atol=1e-12)
            checked_rows+=len(all_x)
            events=json.loads((path.parent/'events.json').read_text())
            verify_costs(events,r['counts'],data['batch_rows'],expected_points=size*(steps+1),gradient_points=size*steps)
            checked_trees+=1
    complete=seen==expected
    if not complete and not args.allow_incomplete:raise ValueError(f'Only {len(seen)}/{len(expected)} records; development incomplete')
    if complete:
        selected=select_development(records,s,digest)
        if (out/'selection.json').exists():assert json.loads((out/'selection.json').read_text())==selected
        (out/'audited-selection.json').write_text(json.dumps(selected,indent=2)+'\n')
    result=dict(planned=len(expected),recorded=len(records),completed=sum(r['status']=='completed' for r in records),
        failures=sum(r['status']!='completed' for r in records),missing=len(expected-seen),
        evidence_passed=True,full_grid_complete=complete,objective_rows_recomputed=checked_rows,
        successful_event_trees_recounted=checked_trees,
        gradient_split_check='execution contract; archived batches do not contain requires_grad flags',
        selection_audited=complete,evaluation_seeds_executed=False)
    (out/'audit-progress.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
