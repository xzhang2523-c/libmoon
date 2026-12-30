import numpy as np
import pytest
import torch

from libmoon.solver.gradient import FOOPSSolver
from libmoon.util import get_problem


class Quadratics:
    n_obj = 2
    n_var = 1

    def evaluate(self, x):
        return 0.5 * (x - x.new_tensor([-0.5, 0.5])).square()


@pytest.mark.parametrize("theta", [1.0, 1.5, 2.0])
def test_foops_matches_analytic_gradients_for_both_gap_signs(theta):
    # Two steps check that the auxiliary point is carried forward. The second
    # start deliberately leaves a poor inner estimate after a single step.
    x0 = np.array([[0.8], [0.1]])
    z0 = np.array([[0.8], [-0.9]])
    x, z = x0.copy(), z0.copy()
    alpha, beta, tau, ell = 0.12, 0.1, 0.2, 0.7
    centers = np.array([-0.5, 0.5])

    def probabilities():
        diff = ((z - centers)**2 - (x - centers)**2) / (2 * tau)
        scores = np.exp(diff)
        return scores / scores.sum(axis=1, keepdims=True), scores.mean(axis=1, keepdims=True)

    expected = []
    for gamma in (0.5, 1.5):
        weights, _ = probabilities()
        z -= beta * ((weights * (z - centers)).sum(1, keepdims=True) + ell * (z - x))
        weights, mean = probabilities()
        gap = -tau * np.log(mean) - 0.5 * ell * (x - z)**2
        expected.append(gap[:, 0])
        dgap = (weights * (x - centers)).sum(1, keepdims=True) - ell * (x - z)
        dx = 2 * (x - 0.25) + gamma * theta * np.sign(gap) * np.abs(gap)**(theta - 1) * dgap
        x -= alpha * dx
    assert expected[0][0] > 0 > expected[0][1]
    solver = FOOPSSolver(Quadratics(), lambda v: (v[0] - 0.25).square(),
                         n_epoch=2, inner_steps=1, alpha=alpha, beta=beta,
                         tau=tau, ell=ell, theta=theta, gamma=lambda t: 0.5 + t)
    result = solver.solve(x0, aux_init=z0)
    np.testing.assert_allclose(result["gap_history"], expected, atol=1e-12)
    np.testing.assert_allclose(result["aux"], z, atol=1e-12)
    np.testing.assert_allclose(result["x"], x, atol=1e-12)
    np.testing.assert_allclose(result["y"], 0.5 * (x - centers)**2, atol=1e-12)


def test_foops_seeks_preference_on_vlmop1_from_independent_starts():
    problem = get_problem("VLMOP1", n_var=2)
    x = torch.tensor([[0.6, -0.6], [-0.3, 0.7]], dtype=torch.double, requires_grad=True)
    before = x.detach().clone()
    result = FOOPSSolver(problem, lambda v: (v.mean() - 0.3).square(), n_epoch=100,
                         inner_steps=10, alpha=0.2, tau=0.01, gamma=1.5).solve(x)
    torch.testing.assert_close(x, before)
    assert x.grad is None
    assert result["n_iter"] == 100
    assert result["y_history"].shape == (100, 2, 2)
    np.testing.assert_allclose(result["y_history"][0], problem.evaluate(before))
    np.testing.assert_allclose(result["x"], 0.3, atol=0.006)
    np.testing.assert_allclose(result["y"], problem.evaluate(result["x"]))
    np.testing.assert_allclose(np.sqrt(result["y"]).sum(axis=1), 1, atol=1e-5)


def test_foops_projects_both_variables_and_respects_zero_gap():
    p = Quadratics()
    p.lbound, p.ubound = -0.5, 0.5
    solver = FOOPSSolver(p, lambda v: -v[0], n_epoch=1, inner_steps=1,
                         alpha=2, beta=10, ell=0, tau=1e-4)
    result = solver.solve(torch.tensor([[0.0], [1.0]]))
    np.testing.assert_array_equal(result["x"], [[0.5], [0.5]])
    np.testing.assert_array_equal(result["aux"], [[0.0], [-0.5]])
    assert result["gap_history"][0, 0] == 0
    assert np.isfinite(result["gap_history"]).all()


@pytest.mark.parametrize("args", [
    {"tau": 0}, {"ell": -1}, {"gamma": float("nan")}, {"theta": 0.5},
    {"alpha": False}, {"beta": -1}, {"inner_steps": 0}, {"n_epoch": 0.5},
])
def test_foops_invalid_settings(args):
    with pytest.raises(ValueError):
        FOOPSSolver(Quadratics(), lambda v: v.sum(), **args)


def test_foops_three_objective_stationary_point():
    class ThreeObjectives:
        n_var, n_obj = 1, 3

        def evaluate(self, x):
            return (x - x.new_tensor([-1.0, 0.0, 1.0])).square()

    x = torch.zeros(1, 1, dtype=torch.float64)
    result = FOOPSSolver(ThreeObjectives(), lambda v: v.square().sum(),
                         n_epoch=3, inner_steps=2).solve(x)
    np.testing.assert_allclose(result["gap_history"], 0, atol=1e-15)
    np.testing.assert_array_equal(result["y"], [[1, 0, 1]])


def test_foops_rejects_bad_callbacks_and_starts():
    x = torch.zeros(2, 1)
    with pytest.raises(ValueError, match="gamma"):
        FOOPSSolver(Quadratics(), lambda v: v.sum(), gamma=lambda t: -1).solve(x)
    for preference in (lambda v: v, lambda v: v.detach().sum()):
        with pytest.raises(ValueError, match="scalar"):
            FOOPSSolver(Quadratics(), preference, inner_steps=1).solve(x)
    solver = FOOPSSolver(Quadratics(), lambda v: v.sum())
    with pytest.raises(ValueError, match="aux_init"):
        solver.solve(x, aux_init=x[:1])
    with pytest.raises(ValueError, match="initial"):
        solver.solve(x.flatten())
