"""PMTL constraint coefficients must map back to every objective."""
import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.pmtl_solver import (
    PMTLCore, get_d_paretomtl, get_d_paretomtl_init,
)
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda


@pytest.mark.parametrize('objectives', [2, 3, 4])
def test_constraint_and_objective_gradient_reconstruction(objectives):
    rng = np.random.RandomState(209 + objectives)
    prefs = rng.dirichlet(np.ones(objectives), 7)
    grads = rng.normal(size=(objectives, objectives + 2))
    values = np.arange(1, objectives + 1, dtype=float)
    for index in range(len(prefs)):
        current = prefs[index] / np.linalg.norm(prefs[index])
        others = np.delete(prefs, index, axis=0)
        diff = others / np.linalg.norm(others, axis=1, keepdims=True) - current
        active = diff @ (values / np.linalg.norm(values)) > 0
        extended = np.concatenate([grads, diff[active] @ grads])
        coefficients = solve_mgda(torch.as_tensor(extended)).numpy()
        actual = get_d_paretomtl(grads, values, prefs, index)
        assert actual.shape == (objectives,)
        np.testing.assert_allclose(actual @ grads, coefficients @ extended,
                                   rtol=1e-6, atol=1e-7)
        initial, finished = get_d_paretomtl_init(grads, values, prefs, index)
        assert initial.shape == (objectives,)
        if active.any():
            vectors = diff[active] @ grads
            weights = (np.ones(1) if len(vectors) == 1 else
                       solve_mgda(torch.as_tensor(vectors)).numpy())
            np.testing.assert_allclose(initial @ grads, weights @ vectors,
                                       rtol=1e-6, atol=1e-7)
            assert not finished
        else:
            np.testing.assert_array_equal(initial, np.zeros(objectives))
            assert finished


def test_three_objective_core_has_consistent_shape_in_both_stages():
    prefs = torch.tensor([[.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])
    core = PMTLCore(3, 4, 100, prefs)
    jac = torch.tensor(np.random.RandomState(19).normal(size=(3, 3, 4)),
                       dtype=torch.float64)
    values = torch.tensor([[1., 2., 3.], [2., 1., 3.], [2., 3., 1.]])
    for second_stage in [False, True]:
        core.stage1_finish = second_stage
        weights = core.get_alpha_array(jac, values, 0)
        assert weights.shape == (3, 3) and torch.isfinite(weights).all()


@pytest.mark.parametrize('objectives', [2, 3])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('second_stage', [False, True])
def test_pmtl_preserves_tensor_and_qp_input_precision(monkeypatch, objectives, dtype, second_stage):
    from libmoon.solver.gradient.methods import pmtl_solver

    # Deliberately make the global default disagree with the actual input.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32 if dtype == torch.float64 else torch.float64)
    seen = []
    native = pmtl_solver.solve_mgda

    def capture(vectors):
        seen.append(vectors.dtype)
        return native(vectors)

    monkeypatch.setattr(pmtl_solver, 'solve_mgda', capture)
    try:
        rng = np.random.RandomState(700 + objectives)
        prefs = torch.as_tensor(rng.dirichlet(np.ones(objectives), 5), dtype=dtype)
        jac = torch.as_tensor(rng.normal(size=(5, objectives, objectives + 2)), dtype=dtype)
        values = torch.as_tensor(rng.uniform(.1, 2., size=(5, objectives)), dtype=dtype)
        core = PMTLCore(objectives, objectives + 2, 100, prefs)
        core.stage1_finish = second_stage
        weights = core.get_alpha_array(jac, values, 0)
        assert weights.dtype == dtype and weights.device == jac.device
        assert weights.shape == (5, objectives) and torch.isfinite(weights).all()
        assert seen and all(value == dtype for value in seen)
    finally:
        torch.set_default_dtype(previous)
