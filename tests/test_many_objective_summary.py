"""Adversarial final-table contracts; synthetic evidence, never real run mutation."""
import copy
import gzip
import itertools
import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from scripts.summarize_many_objective import (METRICS, aggregate, audit_record, audit_run, confined,
    development_jobs, final_plan, independent_selection, sha)

P = json.loads((Path(__file__).resolve().parents[1]/'docs/many_objective_protocol.json').read_text())
DIGEST = 'synthetic-protocol-only'


def development():
    return [dict(task=t,method=m,learning_rate=lr,seed=s,phase='development',protocol_sha256=DIGEST,
                 status='completed',metrics=dict(hv=1.,igd_plus=.2)) for t,m,lr,s in development_jobs(P)]


def evaluation(selection):
    jobs,_ = final_plan(P,selection)
    return [dict(task=t,method=m,learning_rate=lr,seed=s,phase='evaluation',protocol_sha256=DIGEST,
                 status='completed',metrics={name:float(s-410) for name in METRICS}) for t,m,lr,s in jobs]


def test_full_roster_seed_unit_and_sample_std():
    selection=independent_selection(development(),P,DIGEST)
    result=aggregate(evaluation(selection),P,DIGEST,selection)
    assert len(result['groups'])==48 and len(result['slots'])==480
    assert result['full_comparison_ready']
    for g in result['groups']:
        assert g['completed']==10
        assert g['statistics']['hv']['mean']==4.5
        assert g['statistics']['hv']['sample_std']==pytest.approx((55/6)**.5)
        assert g['statistics']['igd_plus']['sample_std']==statistics.stdev(range(10))


@pytest.mark.parametrize('kind',['missing','algorithm_error','oom','invalid_output','infrastructure_error'])
def test_partial_group_never_averages_successes(kind):
    selection=independent_selection(development(),P,DIGEST)
    rows=evaluation(selection)
    if kind=='missing': rows.pop(0)
    else: rows[0].update(status=kind,metrics={'hv':999.,'igd_plus':999.})
    result=aggregate(rows,P,DIGEST,selection)
    assert not result['full_comparison_ready']
    assert result['groups'][0]['statistics'] is None
    assert result['groups'][0]['completed']==9
    assert all(g['statistics'] is not None for g in result['groups'][1:])


@pytest.mark.parametrize('mutation',['duplicate','seed','phase','digest','rate','nan','unknown_status','task','method'])
def test_final_identity_and_metric_rejections(mutation):
    selection=independent_selection(development(),P,DIGEST)
    rows=evaluation(selection)
    if mutation=='duplicate': rows.append(copy.deepcopy(rows[0]))
    elif mutation=='nan': rows[0]['metrics']['hv']=float('nan')
    else:
        field,value={'seed':('seed',310),'phase':('phase','development'), 'digest':('protocol_sha256','old'),
                     'rate':('learning_rate',.003),'unknown_status':('status','running'),
                     'task':('task','zdt1'),'method':('method','old_mgda')}[mutation]
        rows[0][field]=value
    with pytest.raises(ValueError): aggregate(rows,P,DIGEST,selection)


def test_no_selection_and_no_final_scores():
    result=aggregate([],P,DIGEST)
    assert len(result['groups'])==48 and all(g['missing']==10 and g['statistics'] is None for g in result['groups'])
    with pytest.raises(ValueError): aggregate([{}],P,DIGEST)


def test_blocked_method_preserved_and_nsga_unaffected():
    dev=development()
    for r in dev:
        if r['method']=='mgda':r['status']='algorithm_error'
    selection=independent_selection(dev,P,DIGEST)
    result=aggregate(evaluation(selection),P,DIGEST,selection)
    assert len(result['groups'])==48 and len(result['slots'])==480
    blocked=[g for g in result['groups'] if g['method']=='mgda']
    assert len(blocked)==8 and all(g['blocked']==10 and g['statistics'] is None for g in blocked)
    assert all(g['comparison_eligible'] for g in result['groups'] if g['method']=='nsga2')


def test_selection_uses_both_tasks_all_seeds_and_exact_tie_rule():
    rows=development()
    # One failed trial disqualifies a rate even when its successful scores are huge.
    for r in rows:
        if r['method']=='ls' and r['learning_rate']==.01:r['metrics']['hv']=100.
        if r['method']=='ls' and r['learning_rate']==.003:
            r['metrics'].update(hv=1.-5e-13,igd_plus=.1)
    next(r for r in rows if r['task']=='dtlz4-m3' and r['method']=='ls' and r['learning_rate']==.01)['status']='algorithm_error'
    selected=independent_selection(rows,P,DIGEST)
    assert selected['selections']['ls']['3']['learning_rate']==.003
    assert selected['selections']['ls']['5']['learning_rate']==.01
    assert selected['selections']['tche']['3']['learning_rate']==.001
    # Beyond HV tie tolerance, better IGD+ cannot override higher HV.
    for r in rows:
        if r['method']=='ls' and r['learning_rate']==.003:r['metrics']['hv']=1.-2e-12
    assert independent_selection(rows,P,DIGEST)['selections']['ls']['3']['learning_rate']==.001


@pytest.mark.parametrize('mutation',['missing','duplicate','digest','phase','nan'])
def test_development_grid_rejects_bad_evidence(mutation):
    rows=development()
    if mutation=='missing':rows.pop()
    if mutation=='duplicate':rows.append(copy.deepcopy(rows[0]))
    if mutation=='digest':rows[0]['protocol_sha256']='other'
    if mutation=='phase':rows[0]['phase']='evaluation'
    if mutation=='nan':rows[0]['metrics']['igd_plus']=float('nan')
    with pytest.raises(ValueError):independent_selection(rows,P,DIGEST)


def fixture_record(folder):
    from pymoo.problems import get_problem
    from pymoo.indicators.hv import HV
    from scripts.formal_cost_summary import FIELDS
    p=copy.deepcopy(P);p['budget'].update(particles=2,gradient_updates=1)
    t=next(t for t in p['tasks'] if t['id']=='dtlz2-m3')
    x=np.full((2,12),.5); y=get_problem('dtlz2',n_var=12,n_obj=3).evaluate(x)
    init=np.random.default_rng(410).uniform(.05,.95,(2,12))
    np.savez(folder/'raw-endpoint.npz',x=x,y=y,initial_x=init,preferences=np.full((2,3),1/3))
    np.savez(folder/'trajectory.npz',evaluated_x=np.tile(x,(2,1)),evaluated_y=np.tile(y,(2,1)),
             batch_rows=np.array([2,2]),batch_requires_grad=np.array([False,False]))
    counts=dict.fromkeys(FIELDS,0);counts.update(objective_points=4,objective_batches=2,no_grad_points=4)
    events=[dict(id=i,parent=None,kind='objective_batch',status='ok') for i in range(2)]
    with gzip.open(folder/'events.json.gz','wt') as f:json.dump(events,f)
    row=dict(task=t['id'],method='nsga2',seed=410,learning_rate=None,phase='evaluation',
             protocol_sha256=DIGEST,status='completed',dtype='float64',device='cpu',
             requested_updates=None,completed_updates=None,requested_objective_points=4,
             stop_reason='objective_point_budget',counts=counts,
             metrics=dict(hv=float(HV(ref_point=np.full(3,1.1))(y)),igd_plus=0.,g_min=0.,g_median=0.,g_max=0.,
                          nondominated_unique=1,nondominated_fraction=1.,outside_reference_count=0))
    (folder/'started.json').write_text(json.dumps({k:v for k,v in row.items() if k not in ('metrics','counts')}))
    row['artifacts']={f.name:sha(f) for f in folder.iterdir()}
    return row,t,p,y


def test_saved_endpoint_metrics_and_cost_recomputation(tmp_path):
    row,t,p,reference=fixture_record(tmp_path)
    assert audit_record(tmp_path,row,t,p,reference)==4


@pytest.mark.parametrize('mutation',['metric','artifact','counts','endpoint','inventory','budget'])
def test_saved_record_tampering_is_rejected(tmp_path,mutation):
    row,t,p,reference=fixture_record(tmp_path)
    if mutation=='metric':row['metrics']['hv']+=.01
    if mutation=='artifact':(tmp_path/'started.json').write_text('{}')
    if mutation=='counts':row['counts']['objective_points']=5
    if mutation=='endpoint':
        path=tmp_path/'raw-endpoint.npz'
        with np.load(path) as a:arrays={k:a[k] for k in a.files}
        arrays['y']=arrays['y']+.01
        np.savez(path,**arrays);row['artifacts'][path.name]=sha(path)
    if mutation=='inventory':(tmp_path/'unlisted.json').write_text('{}')
    if mutation=='budget':row['requested_objective_points']=3
    with pytest.raises((ValueError,AssertionError)):audit_record(tmp_path,row,t,p,reference)


def test_artifact_path_must_stay_in_run(tmp_path):
    with pytest.raises(ValueError):confined(tmp_path,'../other/result.json')


def test_selection_matches_worker_without_importing_cuda():
    import ast
    source=(Path(__file__).resolve().parents[1]/'scripts/many_objective_worker.py').read_text()
    function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='select_rates')
    scope={'np':np}
    exec(compile(ast.Module(body=[function],type_ignores=[]),'<worker-selection>','exec'),scope)
    rows=development()
    for i,r in enumerate(rows):
        r['metrics'].update(hv=(i%7)/10,igd_plus=(i%11)/10)
    for r in rows:
        if r['method']=='epo':r['status']='algorithm_error'
    assert independent_selection(rows,P,DIGEST)['selections']==scope['select_rates'](rows,P)


def test_binding_and_snapshot_integration(tmp_path,monkeypatch):
    """File/roster integration; endpoint audit is exercised separately above."""
    import scripts.summarize_many_objective as module
    p=copy.deepcopy(P)
    def save(path,obj):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))
    for m in p['methods']:
        path=tmp_path/'source'/m['implementation'].split(':')[0]
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# synthetic frozen source\n')
        m['implementation_sha256']=sha(path)
    for name,ref in p['reference_fronts'].items():
        path=tmp_path/(name+'.npy');np.save(path,np.ones((1,int(name[-1]))))
        ref.update(path=path.name,sha256=sha(path),points=1)
    save(tmp_path/'protocol.json',p);digest=sha(tmp_path/'protocol.json')
    save(tmp_path/'manifest.json',{f.relative_to(tmp_path).as_posix():sha(f) for f in tmp_path.rglob('*') if f.is_file()})
    rows=development()
    for r in rows:r['protocol_sha256']=digest
    selection=independent_selection(rows,p,digest)
    save(tmp_path/'development-results.json',rows);save(tmp_path/'selection.json',selection)
    final=evaluation(selection)
    for r in final:r['protocol_sha256']=digest
    save(tmp_path/'evaluation-results.json',final)
    jobs,blocked=final_plan(p,selection)
    save(tmp_path/'evaluation-binding.json',dict(selection_sha256=sha(tmp_path/'selection.json'),jobs=jobs,blocked=blocked))
    save(tmp_path/'final-slots.json',final+blocked)
    for phase, records in [('development',rows),('evaluation',final)]:
        for i,r in enumerate(records):
            t,m,lr,s=r['task'],r['method'],r['learning_rate'],r['seed']
            save(tmp_path/phase/f'{i:04d}-{t}-{m}-lr{lr}-s{s}'/'result.json',r)
    monkeypatch.setattr(module,'audit_record',lambda *args:0)
    result=audit_run(tmp_path)
    assert result['full_comparison_ready'] and result['final_recorded']==480
    changes=[]
    wrong=copy.deepcopy(selection);wrong['selections']['ls']['3']['learning_rate']=.01
    changes.append(('selection.json',wrong))
    binding=json.loads((tmp_path/'evaluation-binding.json').read_text());binding['selection_sha256']='stale'
    changes.append(('evaluation-binding.json',binding))
    changes.append(('final-slots.json',final[:-1]))
    changes.append(('evaluation-results.json',final+[final[0]]))
    changes.append(('evaluation-results.json',final[:-1]))
    for filename,changed in changes:
        path=tmp_path/filename;original=path.read_bytes()
        try:
            save(path,changed)
            with pytest.raises(ValueError):audit_run(tmp_path)
        finally:path.write_bytes(original)
    source=tmp_path/'source'/p['methods'][0]['implementation']
    source.write_text('# modified\n')
    with pytest.raises(ValueError,match='Frozen'):audit_run(tmp_path)
