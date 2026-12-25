"""Boundary predicates must use the same unexpanded PMGDA tolerance."""
import numpy as np
import pytest
import torch

from libmoon.metrics import preference_ray_report
from libmoon.problem.synthetic.property_cases import CommonQuadratic
from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore, PMGDASolver, constraint
from libmoon.util.ray_boundary import ray_band_state


CASES = [
    ([1.2329615930822284, 1.6806320520968172, 2.0627416847005957],
     [0.24929971988795518, 0.3375350140056022, 0.41316526610644255], False),
    ([1.9771268962507613, 1.5766817572913148, 2.663431383406259],
     [0.31669439822518025, 0.2542983915696062, 0.4290072102052135], True),
    ([1.7236121044850576, 1.9003282606890441, 1.2890838473759025],
     [0.34964654703643283, 0.38635127786840673, 0.26400217509516044], False),
]


@pytest.mark.parametrize('values,ray,expected', CASES)
def test_gate_and_metric_agree_at_original_threshold(values, ray, expected):
    y=torch.tensor(values,dtype=torch.float64)
    p=torch.tensor(ray,dtype=torch.float64)
    approx=float(constraint(y,p).sum())
    distance,inside,precise=ray_band_state(y,p,.01,approx)
    assert precise and inside is expected
    assert preference_ray_report([values],[ray],pmgda_tol=.01)['pmgda_within_tolerance']==[expected]
    assert abs(distance-.01)<1e-14
    core=PMGDACore(3,p[None],h_tol=.01,sigma=.95)
    core.get_alpha(torch.eye(3,dtype=torch.float64),y,0)
    assert core.diagnostics['prediction_steps']==int(expected)
    assert (core.diagnostics['lp_calls']>0) is (not expected)


def test_directional_step_corrects_represented_outside_boundary():
    problem=CommonQuadratic(3)
    x=torch.tensor([[-0.07685384595400238,-0.07252004969939145,-0.023870097615711416]],dtype=torch.float64)
    p=torch.tensor([CASES[0][1]],dtype=torch.float64)
    before=problem.evaluate(x)[0]
    assert not ray_band_state(before,p[0],.01,float(constraint(before,p[0]).sum()))[1]
    result=PMGDASolver(problem,p,step_size=.03,n_epoch=1,tol=None,record_history=False,
                       hv_ref=np.ones(3)*1000).solve(x)
    assert result['preference_satisfied']==[True]
    after=torch.tensor(result['y'][0],dtype=torch.float64)
    assert ray_band_state(after,p[0],.01,float(constraint(after,p[0]).sum()))[1]


def test_zero_gate_for_exactly_collinear_values():
    distance,inside,exact=ray_band_state([1.,.5],[2.,1.],0.,0.)
    assert exact and inside and distance==0.


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_core_uses_constraint_ray_dtype_at_the_gate(device):
    y=torch.tensor([1.235,2.345,3.1],dtype=torch.float32,device=device)
    source_ray=torch.tensor([[.250000013,.320000017,.429999970]],dtype=torch.float64,device=device)
    represented_ray=source_ray[0].to(dtype=y.dtype)
    tolerance=.52463343
    approx=float(constraint(y,source_ray[0]).sum())
    assert ray_band_state(y,represented_ray,tolerance,approx)[1]
    assert not ray_band_state(y,source_ray[0],tolerance,approx)[1]
    core=PMGDACore(3,source_ray,h_tol=tolerance,sigma=.95)
    core.get_alpha(torch.eye(3,dtype=y.dtype,device=device),y,0)
    assert core.diagnostics['prediction_steps']==1


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('values,ray,expected', CASES)
def test_cuda_gate_and_core_agree_at_original_threshold(values, ray, expected):
    y=torch.tensor(values,dtype=torch.float64,device='cuda')
    p=torch.tensor(ray,dtype=torch.float64,device='cuda')
    approx=float(constraint(y,p).sum())
    _,inside,precise=ray_band_state(y,p,.01,approx)
    assert precise and inside is expected
    core=PMGDACore(3,p[None],h_tol=.01,sigma=.95)
    core.get_alpha(torch.eye(3,dtype=torch.float64,device='cuda'),y,0)
    assert core.diagnostics['prediction_steps']==int(expected)
    assert (core.diagnostics['lp_calls']>0) is (not expected)
