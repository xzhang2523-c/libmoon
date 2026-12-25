import itertools
import numpy as np
import pytest
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.indicators.hv import HV
from pymoo.problems import get_problem
from scripts.formal_metrics import igd_plus,quality,reference_front,select_development


def test_igd_plus_orientation_and_blocking():
    ref=np.array([[1.,1.],[2.,2.]])
    assert igd_plus([[0,0]],ref)==0
    assert igd_plus([[3,3]],ref)==pytest.approx(1.5*np.sqrt(2))
    rng=np.random.default_rng(73);y=rng.uniform(0,2,(16,2));front=rng.uniform(0,1,(1031,2))
    expected=IGDPlus(front)(y)
    for block in [1,256,2048]:assert igd_plus(y,front,block)==pytest.approx(expected,abs=1e-14)


@pytest.mark.parametrize('name',['ZDT1','ZDT2','DTLZ2'])
def test_formal_fronts_match_independent_problem_definitions(name):
    ref=reference_front(name,1001)
    p=get_problem(name.lower(),n_var=10,n_obj=2) if name=='DTLZ2' else get_problem(name.lower(),n_var=10)
    x=np.zeros((1001,10));x[:,0]=np.linspace(0,1,1001)
    if name=='DTLZ2':x[:,1:]=.5
    np.testing.assert_allclose(ref,p.evaluate(x),atol=1e-14)


def test_hv_duplicates_outside_and_assigned_ray_semantics():
    y=np.array([[.2,.7],[.2,.7],[.7,.2],[1.2,1.2]])
    report=quality(y,reference_front('ZDT1'),method='ls',preferences=y)
    assert report['hv']==pytest.approx(HV(ref_point=np.array([1.1,1.1]))(y))
    assert report['nondominated_fraction']==.75 and report['nondominated_unique']==2
    assert report['outside_hv_reference']==1 and report['ray_status']=='not_applicable'
    f=np.array([[.4,.8],[.8,.4]]);prefs=np.array([[1.,2.],[2.,1.]])
    aligned=quality(f,reference_front('ZDT1'),method='epo',preferences=prefs)
    assert max(aligned['ray']['angle_degrees'])<1e-10
    assert max(aligned['ray']['epo_imbalance'])<1e-14
    crossed=quality(f,reference_front('ZDT1'),method='epo',preferences=prefs[::-1])
    assert min(crossed['ray']['angle_degrees'])>30
    expected=[]
    for row,p in zip(f,prefs[::-1]):
        unit=p/np.linalg.norm(p);expected.append(np.linalg.norm(row-(row@unit)*unit))
    np.testing.assert_allclose(crossed['ray']['perpendicular_distance'],expected)


def grid():
    config=dict(development_tasks=[dict(id='a'),dict(id='b')],methods=[dict(id='ls')],
        development_seeds=[10,11,12],learning_rates=[.001,.003,.01])
    records=[dict(phase='development',protocol_digest='frozen',task=t,method='ls',seed=s,learning_rate=lr,
        status='completed',metrics=dict(hv=.5,igd_plus=.1))
        for t,s,lr in itertools.product(['a','b'],[10,11,12],config['learning_rates'])]
    return config,records


def test_selection_complete_grid_tie_break_and_failures():
    c,r=grid()
    assert select_development(r,c,'frozen')['methods']['ls']['learning_rate']==.001
    for item in r:
        if item['learning_rate']==.003:item['metrics']['igd_plus']=.05
    assert select_development(r,c,'frozen')['methods']['ls']['learning_rate']==.003
    next(i for i in r if i['learning_rate']==.003)['status']='algorithm_error'
    assert select_development(r,c,'frozen')['methods']['ls']['learning_rate']==.001
    for item in r:item['status']='algorithm_error'
    assert select_development(r,c,'frozen')['methods']['ls']['status']=='development_failed'


def test_selection_rejects_missing_duplicate_and_evaluation_records():
    c,r=grid()
    with pytest.raises(ValueError,match='incomplete'):select_development(r[:-1],c,'frozen')
    with pytest.raises(ValueError,match='duplicate'):select_development(r+[r[0]],c,'frozen')
    r[0]['seed']=100
    with pytest.raises(ValueError,match='Unexpected'):select_development(r,c,'frozen')
