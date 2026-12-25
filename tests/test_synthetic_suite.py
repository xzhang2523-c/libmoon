import numpy as np
import pytest
from pymoo.problems import get_problem as pymoo_problem
from libmoon.util.problems import get_problem
from scripts.synthetic_suite import PROBLEMS, objectives, reference_front, independent_metrics, excluded
from scripts.benchmark_synthetic_suite import run_one
from scripts.benchmark_vlmop1 import config_digest, metrics
from scripts.report_synthetic_suite import audit_record


@pytest.mark.parametrize('name',list(PROBLEMS))
def test_suite_problem_formula_reference_and_metrics(name):
    spec=PROBLEMS[name]
    x=np.random.default_rng(20).uniform(spec['lower'],spec['upper'],(32,spec['n_var']))
    y=objectives(name,x)
    np.testing.assert_allclose(get_problem(name,n_var=spec['n_var']).evaluate(x),y,rtol=1e-12,atol=1e-12)
    front=reference_front(name)
    if name.startswith('ZDT'):
        ref=pymoo_problem(name.lower(),n_var=spec['n_var'])
        np.testing.assert_allclose(ref.evaluate(x),y,rtol=1e-12,atol=1e-12)
        kwargs={'n_points':2000} if name=='ZDT3' else {'n_pareto_points':2000}
        np.testing.assert_allclose(ref.pareto_front(**kwargs),front,rtol=1e-12,atol=1e-12)
    else:
        t=np.linspace(-1,1,2000)/np.sqrt(spec['n_var'])
        np.testing.assert_allclose(objectives(name,np.repeat(t[:,None],spec['n_var'],axis=1)),front,atol=1e-12)
    expected=metrics(y,front,[1.1,1.1])
    for key,value in independent_metrics(y,front).items():
        assert value==pytest.approx(expected[key],rel=1e-10,abs=1e-12)


def test_zdt3_library_reference_uses_precise_segment_boundaries():
    np.testing.assert_allclose(get_problem('ZDT3')._get_pf(2000),
                               pymoo_problem('zdt3').pareto_front(n_points=2000),rtol=0,atol=1e-12)


@pytest.mark.integration
@pytest.mark.parametrize('name,method',[('VLMOP2','grad_epo'),('ZDT1','grad_mgdaub'),
                                      ('ZDT2','grad_tche'),('ZDT3','grad_pmgda'),('ZDT3','grad_epo')])
def test_suite_saved_evidence_and_resume(name,method,tmp_path):
    config=dict(problems=PROBLEMS,solutions=4,steps=3,gradient_lr=0.01,preference_epsilon=0.001,
                hv_reference=[1.1,1.1],reference_points=100,checkpoint_interval=1)
    result=run_one(name,method,0,config,tmp_path)
    assert result['status']==('not_applicable' if excluded(name,method) else 'ok'),result
    path=tmp_path/'runs'/name/method/'seed-0/result.json'
    audit_record(path,config,config_digest(config),name,method,0)
    assert run_one(name,method,0,config,tmp_path)==result
    with pytest.raises(AssertionError):
        run_one(name,method,0,dict(config,steps=4),tmp_path)
    if result['status']=='ok':
        with np.load(path.with_name('arrays.npz')) as source:
            raw={key:source[key] for key in source.files}
        raw['y'][0,0]+=0.5
        np.savez_compressed(path.with_name('arrays.npz'),**raw)
        with pytest.raises(AssertionError):
            audit_record(path,config,config_digest(config),name,method,0)
