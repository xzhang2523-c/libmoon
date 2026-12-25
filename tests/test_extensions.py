import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

from libmoon.metrics import compute_hv
from libmoon.solver.gradient.methods import GradientCallbackSolver
from libmoon.solver.gradient.methods.base_solver import GradAggSolver


@pytest.fixture(scope='module')
def tutorial():
    return runpy.run_path(str(Path(__file__).resolve().parents[1]/'examples/custom_problem_and_method.py'))


DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_custom_problem_analytic_jacobian_and_adam_step(tutorial, device, dtype):
    problem = tutorial['ShiftedQuadratics']()
    x = torch.tensor([[.3, -.4], [-.2, .5]], device=device, dtype=dtype)
    weights = torch.tensor([[.2, .8], [.7, .3]], device=device, dtype=dtype)
    expected_j = torch.stack((2*(x-torch.tensor([1., 0.], device=device)),
                              2*(x-torch.tensor([-1., 0.], device=device))), dim=1)
    expected_g = torch.stack((2*(x[:, 0]-(weights[:, 0]-weights[:, 1])), 2*x[:, 1]), dim=1)
    original_x, original_w = x.clone(), weights.clone()
    calls = []
    def callback(**inputs):
        torch.testing.assert_close(inputs['jacobian'], expected_j)
        assert not any(inputs[name].requires_grad for name in ('jacobian','decisions','losses','preferences'))
        calls.append(inputs['iteration'])
        gradient = tutorial['weighted_gradient'](**inputs)
        # Editing snapshots cannot alter the optimizer, objective graph or inputs.
        for name in ('jacobian','decisions','losses','preferences'):
            inputs[name].zero_()
        return gradient
    ref = [15., 15.]
    solver = GradientCallbackSolver(problem, weights, callback, preference_meaning='scalarization_weights',
        hv_ref=ref, step_size=.05, n_epoch=1)
    result = solver.solve(x)
    expected_x = x-.05*expected_g/(expected_g.abs()+1e-8)
    np.testing.assert_allclose(result['x'], expected_x.cpu(), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(result['y'], problem.evaluate(result['x']), rtol=1e-6)
    np.testing.assert_array_equal(result['hv_ref'], ref)
    assert result['hv_history'][0] == pytest.approx(compute_hv(problem.evaluate(x).cpu().numpy(), ref_point=ref))
    torch.testing.assert_close(x, original_x, rtol=0, atol=0)
    torch.testing.assert_close(weights, original_w, rtol=0, atol=0)
    assert calls == [0] and result['stop_reason'] == 'max_epochs'


@pytest.mark.parametrize('device', DEVICES)
def test_known_callback_matches_existing_linear_scalarization(tutorial, device):
    problem = tutorial['ShiftedQuadratics']()
    x = torch.tensor([[.2, -.6], [-.7, .5]], dtype=torch.float64, device=device)
    w = torch.tensor([[.3, .7], [.8, .2]], dtype=torch.float64, device=device)
    callback = GradientCallbackSolver(problem, w, tutorial['weighted_gradient'],
        preference_meaning='scalarization_weights', hv_ref=[15,15], step_size=.05, n_epoch=10)
    existing = GradAggSolver(problem, w, agg_name='LS', step_size=.05, n_epoch=10, tol=None)
    np.testing.assert_allclose(callback.solve(x)['x'], existing.solve(x)['x'], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('bad', ['numpy', 'shape', 'dtype', 'nonfinite'])
def test_invalid_callback_results_are_not_silently_converted(tutorial, bad):
    def callback(**inputs):
        x = inputs['decisions']
        return {'numpy': lambda: x.numpy(), 'shape': lambda: x[0],
                'dtype': lambda: x.double(), 'nonfinite': lambda: x*float('nan')}[bad]()
    solver = GradientCallbackSolver(tutorial['ShiftedQuadratics'](), [[.5,.5]], callback,
        preference_meaning='weights', hv_ref=[15,15], n_epoch=1)
    with pytest.raises((ValueError, TypeError), match='[Cc]allback'):
        solver.solve(torch.tensor([[.3,.4]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_cuda_callback_rejects_cpu_gradient(tutorial):
    solver = GradientCallbackSolver(tutorial['ShiftedQuadratics'](), [[.5,.5]],
        lambda **inputs: inputs['decisions'].cpu(), preference_meaning='weights', hv_ref=[15,15], n_epoch=1)
    with pytest.raises(ValueError, match='device'):
        solver.solve(torch.tensor([[.3,.4]], device='cuda'))


def test_callback_exception_propagates_without_fallback(tutorial):
    def failure(**inputs):
        raise RuntimeError('external method failed')
    solver = GradientCallbackSolver(tutorial['ShiftedQuadratics'](), [[.5,.5]], failure,
        preference_meaning='weights', hv_ref=[15,15], n_epoch=1)
    with pytest.raises(RuntimeError, match='external method failed'):
        solver.solve(torch.tensor([[.3,.4]]))


@pytest.mark.parametrize('device', DEVICES)
def test_extension_tutorial_complete_workflow(tutorial, tmp_path, device):
    path = tmp_path/'result.npz'
    report = tutorial['run'](path, device=device, epochs=80)
    assert report == tutorial['verify'](path)
    assert report['iterations'] == 80 and report['device'] == device
    assert report['max_weighted_objective_gap'] >= 0
    with np.load(path) as a:
        values = dict(a)
    values['y'] = values['y']+.1
    np.savez(path, **values)
    with pytest.raises(AssertionError):
        tutorial['verify'](path)


def test_extension_rejects_unsupported_constraints_and_invalid_reference(tutorial):
    problem = tutorial['ShiftedQuadratics']()
    args = (problem, [[.5,.5]], tutorial['weighted_gradient'])
    with pytest.raises(ValueError, match='hv_ref'):
        GradientCallbackSolver(*args, preference_meaning='weights', hv_ref=[15])
    problem.n_cons = 1
    with pytest.raises(ValueError, match='box-constrained'):
        GradientCallbackSolver(*args, preference_meaning='weights', hv_ref=[15,15])


def test_extension_rejects_infeasible_initial_state_and_degenerate_box(tutorial):
    problem = tutorial['ShiftedQuadratics']()
    solver = GradientCallbackSolver(problem, [[.5,.5]], tutorial['weighted_gradient'],
        preference_meaning='weights', hv_ref=[15,15])
    with pytest.raises(ValueError, match='inside the box'):
        solver.solve(torch.tensor([[3.,0.]]))
    problem.ubound = problem.lbound+1e-6
    with pytest.raises(ValueError, match='width'):
        solver.solve(torch.tensor([[-2.,-2.]]))
