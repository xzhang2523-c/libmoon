"""Regression tests for finite projected steps in the directional PMGDA solver."""
import numpy as np
import pytest
import torch

from libmoon.problem.synthetic.vlmop import VLMOP1
from libmoon.problem.synthetic.zdt import ZDT1
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver
from libmoon.solver.gradient.methods.preference_step import _face_prediction


def test_representable_zero_step_is_not_a_success():
    x = torch.tensor([[.125, -.125]])
    solver = PMGDASolver(VLMOP1(2), torch.tensor([[.5, .5]]),
                         n_epoch=1, step_size=1e-20, tol=None)
    result = solver.solve(x)
    details = result['step_diagnostics']
    np.testing.assert_array_equal(result['x'], x.numpy())
    assert details['accepted_steps'] == 0
    assert details['stalled_steps'] == 1
    assert details['zero_displacements'] >= 1


def test_rounded_tangent_at_gate_uses_inward_fallback():
    # Frozen float32 VLMOP1 state where repeated halving used to accept x + 0.
    x = torch.tensor([[.2368209213, .8077330589, -.1246958300, .8602869511,
                       -.01068706717, -.1537129581, .2197830081, .9378767610,
                       .8494704962, -.0870215371]], dtype=torch.float32)
    pref = torch.tensor([[.2263548374, .7736451626]], dtype=x.dtype)
    p = VLMOP1(10)
    result = PMGDASolver(p, pref, step_size=.01, n_epoch=1, tol=None).solve(x)
    assert result['step_diagnostics']['inward_fallback_steps'] == 1
    assert result['step_diagnostics']['zero_displacements'] >= 1
    assert result['preference_satisfied'] == [True]
    assert (result['y'] < p.evaluate(x).numpy()).all()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_zdt1_zero_first_component_and_bound_projection(dtype):
    problem = ZDT1(4)
    x = torch.tensor([[0., .4, .2, .1], [.01, .7, .6, .4]], dtype=dtype)
    original = x.clone()
    pref = torch.tensor([[.01, .99], [.99, .01]], dtype=dtype)
    result = PMGDASolver(problem, pref, step_size=.3, n_epoch=7, tol=None,
                         hv_ref=[1., 1.]).solve(x)
    assert torch.equal(x, original)
    assert np.all(problem.lbound == 0)
    assert np.isfinite(result['y_history']).all()
    assert (result['x'][:, 0] > 0).all()
    assert (result['x'] >= 0).all() and (result['x'] <= 1).all()
    assert (problem.gradient_lbound[1:] == 0).all()
    np.testing.assert_array_equal(result['y'], problem.evaluate(torch.from_numpy(result['x'])).numpy())
    no_steps = PMGDASolver(problem, pref, n_epoch=0, hv_ref=[1., 1.]).solve(x)
    np.testing.assert_array_equal(no_steps['x'], original.numpy())


def test_face_prediction_restores_tangency_after_blocking():
    # Two free variables can still decrease together while the third is fixed.
    jac = torch.tensor([[1., 0., 1.], [0., 1., 0.]], dtype=torch.float64)
    c = jac.new_tensor([1., -1.])
    direction = jac.new_tensor([-1., -2., -1.])
    point = jac.new_tensor([.2, .2, 0.])
    stats = dict(face_predictions=0)
    d, grad = _face_prediction(jac, c, direction, point, 0., 1., stats)
    assert stats['face_predictions'] == 1 and d[2] == 0
    assert (jac @ d < 0).all()
    assert abs(float(c @ jac @ d)) < 1e-12
    assert grad[2] == 0


def test_normalization_is_opt_in_and_does_not_apply_to_adam():
    p = VLMOP1(2)
    x = torch.tensor([[.21, -.21]], dtype=torch.float64)
    pref = torch.tensor([[.5, .5]], dtype=x.dtype)
    r = PMGDASolver(p, pref, step_size=.01, n_epoch=1, tol=None, normalize_direction=True).solve(x)
    assert np.linalg.norm(r['x'] - x.numpy()) == pytest.approx(.01)
    assert r['preference_satisfied'] == [True]
    with pytest.raises(ValueError, match='normalize_direction'):
        PMGDASolver(p, pref, update_rule='legacy_adam', normalize_direction=True)
