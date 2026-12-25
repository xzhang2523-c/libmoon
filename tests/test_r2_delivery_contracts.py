"""R2 user-visible inference and LP contract regressions; no training."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch
from cvxopt import matrix

from libmoon.model.lora_model import TabularLoRANetwork
from libmoon.model.tabular_predictor import TabularPredictor
from libmoon.solver.gradient.methods import epo_solver as epo
from libmoon.solver.gradient.methods import pmgda_solver as pm
from libmoon.solver.gradient.methods.core.lp_validation import validate_lp_solution


@pytest.fixture
def bundle(tmp_path):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = TabularLoRANetwork(8)
        torch.save(model.state_dict(), tmp_path/'weights.pt')
    finally:
        torch.set_default_dtype(previous)
    columns = ['EDUCATION','MARRIAGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
    metadata = dict(schema_version=1, feature_recipe_version=1, architecture='M1_lora_rank5',
        dtype='float32', dataset='credit', compas_features=None, credit_features='baseline',
        threshold=.5, input_dim=8, raw_columns=columns,
        preprocessor=dict(numeric=[], categorical=[dict(name=c,values=[0]) for c in columns],
                          feature_names=columns, mean=[0.]*8, scale=[1.]*8),
        weights_sha256=hashlib.sha256((tmp_path/'weights.pt').read_bytes()).hexdigest())
    (tmp_path/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
    return tmp_path, pd.DataFrame({c:[0,0] for c in columns})


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason='CUDA unavailable'))])
@pytest.mark.parametrize('load_dtype,predict_dtype',[
    (torch.float32,torch.float32),(torch.float64,torch.float64),
    (torch.float64,torch.float32),(torch.float32,torch.float64)])
def test_bundle_default_dtype_isolation(bundle,device,load_dtype,predict_dtype):
    path, raw = bundle
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        baseline = TabularPredictor.load(path,device=device).predict(raw,[[.5,.5]])['logits']
        torch.set_default_dtype(load_dtype)
        predictor = TabularPredictor.load(path,device=device)
        assert torch.get_default_dtype() == load_dtype
        assert all(p.dtype == torch.float32 for p in predictor.network.parameters())
        torch.set_default_dtype(predict_dtype)
        actual = predictor.predict(raw,[[.5,.5]])['logits']
        assert torch.get_default_dtype() == predict_dtype
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual,baseline)
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize('z',[[0,0,2,0],[-1,0,2,10],[0,0,1,-10],
                              [0,0,np.nan,0],[0,0,1]])
def test_pmgda_rejects_backend_false_optimal(monkeypatch,z):
    monkeypatch.setattr(pm.solvers,'lp',lambda *a,**k:{'status':'optimal','x':matrix(np.array(z,dtype=float))})
    with pytest.raises(RuntimeError,match='invalid solution') as caught:
        pm.solve_pmgda(torch.eye(2,dtype=torch.float64),torch.ones(2,dtype=torch.float64),1.,.1,.95)
    assert caught.value.certificate['reason']


def test_pmgda_valid_internal_weights_need_not_give_simplex_coefficients(monkeypatch):
    monkeypatch.setattr(pm.solvers,'lp',lambda *a,**k:{'status':'optimal','x':matrix([0.,0.,1.,0.])})
    alpha=pm.solve_pmgda(torch.eye(2,dtype=torch.float64),torch.ones(2,dtype=torch.float64),1.,.1,.95)
    np.testing.assert_allclose(alpha.numpy(),[2**-.5,2**-.5])
    assert not np.isclose(float(alpha.sum()),1.)


@pytest.mark.parametrize('scale',[1e-80,1.,1e80])
def test_each_constraint_has_its_own_scale(scale):
    a=np.array([[scale,0.],[0.,1e80]])
    b=np.array([scale,1e80])
    validate_lp_solution(np.ones(2),2,a,b,np.ones((1,2)),np.array([2.]))
    with pytest.raises(RuntimeError,match='inequality'):
        validate_lp_solution(np.array([1.01,1.]),2,a,b,np.ones((1,2)),np.array([2.01]))


@pytest.mark.parametrize('mode',['bal','dom','rel'])
def test_epo_rejects_simplex_weights_violating_active_branch(monkeypatch,mode):
    solver=epo.EPO_LP(2,2,np.ones(2))
    def false_optimal(problem,**kwargs):
        solver.alpha.value=np.array([1.,0.])
        problem._status=epo.cp.OPTIMAL
        return 0.
    monkeypatch.setattr(epo.cp.Problem,'solve',false_optimal)
    with pytest.raises(RuntimeError,match='inequality'):
        solver.get_alpha([1.,2.] if mode=='bal' else [1.,1.],
                         np.array([[1.,-2.],[-2.,4.]]),C=True,relax=mode=='rel')
    assert solver.last_certificate['inequality_scaled_residual'] > 1e-7
    assert solver.failure_count == 1


@pytest.mark.parametrize('mode',['bal','dom','rel'])
def test_epo_native_backend_valid_solution(mode):
    solver=epo.EPO_LP(2,2,np.ones(2))
    alpha=solver.get_alpha([1.,2.] if mode=='bal' else [1.,1.],np.eye(2),relax=mode=='rel')
    np.testing.assert_allclose(alpha.sum(),1.,atol=1e-7)
    assert solver.last_certificate['inequality_scaled_residual'] <= 1e-7


def test_epo_dominance_adjustment_constraint_is_only_relaxed_explicitly(monkeypatch):
    solver=epo.EPO_LP(2,2,np.ones(2),eps=2.)
    def false_optimal(problem,**kwargs):
        solver.alpha.value=np.array([1.,0.])
        problem._status=epo.cp.OPTIMAL
        return 0.
    monkeypatch.setattr(epo.cp.Problem,'solve',false_optimal)
    # C alpha >= 0 and simplex hold; only the extra Ca constraint is violated.
    with pytest.raises(RuntimeError,match='inequality'):
        solver.get_alpha([1.,2.],np.eye(2),relax=False)
    np.testing.assert_array_equal(solver.get_alpha([1.,2.],np.eye(2),relax=True),[1.,0.])
