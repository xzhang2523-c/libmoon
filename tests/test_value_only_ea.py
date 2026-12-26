"""Value-only transport, query caps and no-query checkpoint reconstruction."""
import json
import random

import numpy as np
import pytest

pytest.importorskip('pymoo',minversion='0.6.2')
from libmoon.solver.value_only_ea import (  # noqa: E402
    run_value_only,resume_value_only,observed_front,paired_initial_design,
)


def values(x,m=2):
    result=[np.sum(x*x,axis=1),np.sum((x-.7)**2,axis=1)]
    if m==3:result.append(np.sum((x-.2)**2,axis=1))
    return np.column_stack(result)


@pytest.mark.parametrize('method',['nsga2','moead','smsemoa','sobol'])
@pytest.mark.parametrize('m',[2,3])
def test_mid_batch_fresh_recovery_preserves_future_queries_and_budget(tmp_path,method,m):
    args=dict(identity='fixture',bounds=[[0.]*4,[1.]*4],n_obj=m,reference=[5.]*m,
              method=method,seed=2,budget=31,population_size=15)
    counts={'whole':0,'split':0,'load':0}
    def callback(label):
        def f(x):counts[label]+=len(x);return values(x,m)
        return f
    run_value_only(callback('whole'),**args,output=tmp_path/'whole')
    run_value_only(callback('split'),**args,output=tmp_path/'prefix',stop_after=17)
    cp=tmp_path/'prefix/checkpoint.json';original=cp.read_bytes()
    resume_value_only(callback('load'),cp,identity='fixture',output=tmp_path/'loaded',stop_after=17)
    assert counts['load']==0
    final=resume_value_only(callback('split'),cp,identity='fixture',output=tmp_path/'suffix')
    assert counts['whole']==counts['split']==31 and final['attempted']==final['completed']==31
    assert final['remaining']==final['failed']==0 and cp.read_bytes()==original
    a=json.loads((tmp_path/'whole/checkpoint.json').read_text())['state']
    b=json.loads((tmp_path/'suffix/checkpoint.json').read_text())['state']
    for k in ('config','x','y','batches','pending_unit_x','pending_raw_y','backend_witness'):
        assert a[k]==b[k],k
    metrics=observed_front(tmp_path/'suffix/checkpoint.json')
    assert metrics['queries']==31 and metrics['hypervolume']>=0 and metrics['nondominated_count']>0


def test_failed_oracle_attempts_spend_budget_and_block_unsafe_recovery(tmp_path):
    calls=0
    def callback(x):
        nonlocal calls
        calls+=len(x)
        if calls>15:raise ArithmeticError('controlled failure')
        return values(x)
    with pytest.raises(ArithmeticError):
        run_value_only(callback,identity='fixture',bounds=[[0.]*4,[1.]*4],n_obj=2,
            reference=[5.,5.],output=tmp_path/'failed',budget=40)
    fail=json.loads((tmp_path/'failed/failure.json').read_text())
    assert fail['attempted']==30 and fail['succeeded']==15 and fail['failed']==15
    with pytest.raises(ValueError,match='Journal differs'):
        resume_value_only(callback,tmp_path/'failed/checkpoint.json',identity='fixture',output=tmp_path/'invalid')
    assert calls==30


@pytest.mark.parametrize('method',['nsga2','moead','smsemoa','sobol'])
def test_zero_query_load_and_caller_randomness(tmp_path,method):
    a=np.random.get_state();b=random.getstate()
    def forbidden(_):raise AssertionError('No callback on zero-query boundary')
    result=run_value_only(forbidden,identity='fixture',bounds=[[0.]*4,[1.]*4],n_obj=2,
        reference=[5.,5.],method=method,output=tmp_path/'zero',budget=30,stop_after=0)
    assert result['attempted']==0
    resume_value_only(forbidden,tmp_path/'zero/checkpoint.json',identity='fixture',output=tmp_path/'copy',stop_after=0)
    aa=np.random.get_state()
    assert a[0]==aa[0] and np.array_equal(a[1],aa[1]) and a[2:]==aa[2:] and b==random.getstate()


@pytest.mark.parametrize('method',['nsga2','moead','smsemoa'])
def test_queries_match_direct_pymoo_algorithm(tmp_path,method):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.sms import SMSEMOA
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.core.problem import Problem
    from pymoo.core.termination import NoTermination
    from pymoo.decomposition.tchebicheff import Tchebicheff
    initial=paired_initial_design(4,15,1);actual=[]
    class Fixture(Problem):
        def __init__(self):super().__init__(n_var=4,n_obj=2,xl=np.zeros(4),xu=np.ones(4))
        def _evaluate(self,x,out,*args,**kwargs):actual.extend(x.tolist());out['F']=values(x)
    if method=='nsga2':native=NSGA2(pop_size=15,sampling=initial.copy())
    elif method=='smsemoa':
        native=SMSEMOA(pop_size=15,sampling=initial.copy(),n_offsprings=1,normalize=True)
    else:
        from pymoo.util.ref_dirs import get_reference_directions
        native=MOEAD(ref_dirs=get_reference_directions('das-dennis',2,n_partitions=14),
            n_neighbors=10,prob_neighbor_mating=.9,decomposition=Tchebicheff(),sampling=initial.copy())
    native.setup(Fixture(),termination=NoTermination(),seed=1,verbose=False)
    while native.evaluator.n_eval<30:native.next()
    run_value_only(values,identity='fixture',bounds=[[0.]*4,[1.]*4],n_obj=2,reference=[5.,5.],
        method=method,seed=1,budget=30,population_size=15,output=tmp_path/'adapted')
    state=json.loads((tmp_path/'adapted/checkpoint.json').read_text())['state']
    assert actual==state['x']
    assert np.array_equal(native.pop.get('X'),np.asarray(state['backend_witness']['population_x']))


def test_affine_objective_units_keep_raw_journal_and_transform_backend(tmp_path):
    def raw(x):return values(x)*np.array([20.,.1])+np.array([100.,-3.])
    run_value_only(raw,identity='scaled-fixture',bounds=[[2.]*4,[3.]*4],n_obj=2,
        reference=[1000.,10.],objective_offset=[100.,-3.],objective_scale=[20.,.1],
        method='nsga2',budget=30,output=tmp_path/'scaled')
    s=json.loads((tmp_path/'scaled/checkpoint.json').read_text())['state']
    assert np.array_equal(np.asarray(s['y']),raw(np.asarray(s['x'])))
    lookup={tuple(x):y for x,y in zip(s['x'],s['y'])}
    expected=[]
    for unit in s['backend_witness']['population_x']:
        physical=2+np.asarray(unit)
        expected.append((np.asarray(lookup[tuple(physical)])-[100.,-3.])/[20.,.1])
    assert np.array_equal(np.asarray(expected),np.asarray(s['backend_witness']['population_f']))
