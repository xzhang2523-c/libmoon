"""Independent saved-run audit; does not run an optimizer or call worker metrics."""
from pathlib import Path
import hashlib
import json

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from scripts.formal_problems import independent_objectives
from scripts.formal_metrics import reference_front
from scripts.audit_cost_events import verify_costs, recount_events


def compare(actual, expected):
    if isinstance(expected, dict):
        assert set(actual)==set(expected)
        for key in expected:compare(actual[key],expected[key])
    elif isinstance(expected, (str, bool)) or expected is None:
        assert actual==expected
    else:
        np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-11)


def ray_metrics(y, preferences):
    unit=preferences/np.linalg.norm(preferences,axis=1)[:,None]
    projection=(y*unit).sum(axis=1)
    distance=np.linalg.norm(y-projection[:,None]*unit,axis=1)
    angle=np.degrees(np.arctan2(distance,projection))
    scaled=y/preferences
    probability=scaled/scaled.sum(axis=1)[:,None]
    terms=np.zeros_like(probability)
    positive=probability>0
    terms[positive]=probability[positive]*np.log(2*probability[positive])
    imbalance=terms.sum(axis=1).clip(min=0)
    domain=(y>0).all(axis=1)
    epo=domain & (imbalance<=1e-4)
    pmgda=distance<=.01
    return dict(angle_degrees=angle,perpendicular_distance=distance,
                relative_perpendicular_distance=distance/np.linalg.norm(y,axis=1),
                epo_imbalance=imbalance,epo_positive_domain=domain,epo_within_tolerance=epo,
                pmgda_within_tolerance=pmgda,
                summary=dict(points=len(y),mean_angle_degrees=angle.mean(),max_angle_degrees=angle.max(),
                             mean_perpendicular_distance=distance.mean(),max_perpendicular_distance=distance.max(),
                             epo_satisfied=int(epo.sum()),pmgda_satisfied=int(pmgda.sum())),
                settings=dict(epo_tol=1e-4,pmgda_tol=.01,preference_meaning='positive_target_ray'))


def audit_run(folder, task, config, expected_identity):
    """Bind identity, hashes, raw evaluations, costs and every reported metric."""
    folder=Path(folder)
    record=json.loads((folder/'result.json').read_text())
    assert set(expected_identity)=={'phase','task','method','seed','learning_rate','protocol_digest'}
    assert all(record[k]==v for k,v in expected_identity.items())
    assert record['task']==task['id'] and record['attempt']==1
    identity=hashlib.sha256(json.dumps(expected_identity,sort_keys=True).encode()).hexdigest()[:24]
    assert record['run_id']==identity
    completed=record['status']=='completed'
    required={'started.json','events.json','arrays.npz'} if completed else {'started.json','events.json','error.log'}
    assert required<=set(record['artifacts'])
    assert set(record['artifacts'])=={p.name for p in folder.iterdir() if p.is_file() and p.name!='result.json'}
    for name,digest in record['artifacts'].items():
        assert Path(name).name==name
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest
    started=json.loads((folder/'started.json').read_text())
    for key in started:assert record[key]==started[key]
    external=record['method']=='nsga2'
    assert record['dtype']=='float64'
    assert record['device']==(config['nsga2']['device'] if external else config['device'])
    size,steps=config['particles'],config['updates']
    budget=size*(steps+1)
    assert record['requested_objective_points']==budget
    assert record['requested_updates']==(None if external else steps)
    events=json.loads((folder/'events.json').read_text())
    counts=record['counts']
    observed=recount_events(events,require_success=completed)
    for key,value in observed.items():assert counts[key]==value
    if not completed:
        assert record['status'] in {'oom','nonfinite','invalid_output','algorithm_error'}
        assert record['error_type'] and (folder/'error.log').read_text()
        assert 0<=counts['objective_points']<=budget
        if not (folder/'prefix.npz').exists():
            assert counts['gradient_enabled_points']==counts['no_grad_points']==0
            return dict(status=record['status'],completed=False,objective_rows_recomputed=0,prefix_available=False)
    file=folder/('arrays.npz' if completed else 'prefix.npz')
    with np.load(file) as data:
        all_x,all_y=(data['evaluated_x'],data['evaluated_y']) if completed else (data['x'],data['y'])
        rows,flags=data['batch_rows'],data['batch_requires_grad']
        assert rows.ndim==flags.ndim==1 and len(rows)==len(flags)
        assert rows.dtype.kind in 'iu' and flags.dtype==np.bool_ and (rows>0).all()
        assert int(rows.sum())==len(all_x)==len(all_y)
        assert all_x.shape[1]==task['n_var'] and all_y.shape[1]==2
        assert np.isfinite(all_x).all() and np.isfinite(all_y).all()
        lo=-1 if task['name']=='VLMOP2' else 0
        assert (all_x>=lo).all() and (all_x<=1).all()
        np.testing.assert_allclose(all_y,independent_objectives(task,all_x),rtol=1e-10,atol=1e-12)
        margin=config['initialization_margin']
        initial=np.random.default_rng(record['seed']).uniform(lo+margin*(1-lo),1-margin*(1-lo),(size,task['n_var']))
        np.testing.assert_array_equal(data['initial'],initial)
        np.testing.assert_array_equal(all_x[:size],initial)
        w=np.linspace(config['preference_margin'],1-config['preference_margin'],size)
        preferences=np.column_stack([w,1-w])
        np.testing.assert_array_equal(data['preferences'],preferences)
        gradient=int(rows[flags].sum())
        assert counts['gradient_enabled_points']==gradient
        assert counts['no_grad_points']==len(all_x)-gradient
        if not completed:
            assert counts['objective_points']>=len(all_x) and counts['objective_batches']>=len(rows)
            return dict(status=record['status'],completed=False,objective_rows_recomputed=len(all_x),prefix_available=True)
        verify_costs(events,counts,rows,expected_points=budget,gradient_points=gradient)
        if external:
            assert not flags.any() and record['completed_updates'] is None
            assert record['stop_reason']=='objective_point_budget'
        else:
            np.testing.assert_array_equal(rows,np.full(steps+1,size))
            np.testing.assert_array_equal(flags,np.array([True]*steps+[False]))
            assert record['completed_updates']==steps and record['stop_reason']=='max_epochs'
            np.testing.assert_array_equal(data['x'],all_x[-size:])
            np.testing.assert_array_equal(data['y'],all_y[-size:])
        x,y=data['x'],data['y']
        assert x.shape==(size,task['n_var']) and y.shape==(size,2)
        # NSGA's surviving population need not be its final evaluation batch,
        # but every returned individual must be one that was actually evaluated.
        for point,value in zip(x,y):
            matches=np.all(all_x==point,axis=1)&np.all(all_y==value,axis=1)
            assert matches.any()
        nd=NonDominatedSorting().do(y,only_non_dominated_front=True)
        reference=reference_front(task['name'],config['front_samples'])
        metrics=dict(hv=float(HV(ref_point=np.asarray(task['hv_ref']))(y)),
                     igd_plus=float(IGDPlus(reference)(y)),nondominated_fraction=len(nd)/len(y),
                     nondominated_unique=len(np.unique(y[nd],axis=0)),
                     outside_hv_reference=int(np.any(y>np.asarray(task['hv_ref']),axis=1).sum()),
                     ray_status='not_applicable',ray=None)
        if record['method'] in {'epo','pmgda'}:
            if np.any(y<0) or np.any(np.max(y,axis=1)==0):
                metrics['ray_status']='undefined_objective_domain'
            else:
                metrics.update(ray_status='reported',ray=ray_metrics(y,preferences))
        compare(record['metrics'],metrics)
    return dict(status=record['status'],completed=True,objective_rows_recomputed=budget,
                gradient_points_from_flags=gradient,metrics_recomputed=True)
