import numpy as np
import pytest
import torch

from libmoon.solver.gradient import FEREROSolver, PMMSolver, ParetoM3Solver, SURFSolver, select_pom
from libmoon.solver.gradient.methods.surf_solver import _refine_cdf
from libmoon.util import get_problem


def test_surf_redistributes_weights_and_reduces_gap_variation():
    problem = get_problem("VLMOP1", n_var=2)
    x = torch.zeros(11, 2, dtype=torch.double)
    result = SURFSolver(problem, n_rounds=5, n_epoch=100, step_size=0.04).solve(x)
    assert np.all(np.diff(result["cdf"]) >= 0)
    assert np.all(np.diff(result["weights"][:, 0]) > 0)
    np.testing.assert_allclose(problem.evaluate(result["x"]), result["y"], atol=1e-6)
    gaps = np.linalg.norm(np.diff(result["y_history"], axis=1), axis=-1)
    cv = gaps.std(1) / gaps.mean(1)
    assert cv[-1] < 0.5 * cv[0]
    grid = np.linspace(0, 1, 11)
    np.testing.assert_array_equal(_refine_cdf(grid, grid, grid, np.ones((11, 2)), .5), grid)
    with pytest.raises(ValueError, match="exactly two"):
        SURFSolver(get_problem("DTLZ2", n_obj=3))


def test_ferero_relative_and_absolute_constraints():
    p = get_problem("VLMOP1", n_var=2)
    x = torch.zeros(2, 2, dtype=torch.double)
    rays = np.array([[.2, .8], [.8, .2]])
    result = FEREROSolver(p, rays, n_epoch=15, step_size=.5).solve(x)
    y = result["y"]
    np.testing.assert_allclose(y / y.sum(1, keepdims=True), rays, atol=1e-4)
    out = FEREROSolver(p, inequalities=([[1, 0]], [0.16]), n_epoch=12, step_size=.6).solve(x[:1])
    assert out["y"][0, 0] <= .1601
    assert np.array_equal(x.numpy(), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        FEREROSolver(p, [[0., 0.]])
    with pytest.raises(ValueError):
        FEREROSolver(p, equalities=([[1]], [2.0]))


@pytest.mark.parametrize("solver", [PMMSolver, ParetoM3Solver])
def test_preference_on_pareto_set(solver):
    p = get_problem("VLMOP1", n_var=2)
    x = torch.zeros(1, 2, dtype=torch.double)
    result = solver(p, lambda z: (z - 0.25).square().sum(), n_epoch=150).solve(x)
    np.testing.assert_allclose(result["x"], .25, atol=.005)
    np.testing.assert_allclose(p.evaluate(result["x"]), result["y"])
    assert result["y_history"].shape == (150, 1, 2)
    np.testing.assert_allclose(result["weights"].sum(1), 1)
    assert result["weights"].min() >= 0
    with pytest.raises(ValueError):
        solver(p, lambda z: z.sum()).solve(x, [[0, 0]])


def test_pom_filters_dominated_candidates_and_uses_posterior_draws():
    y = np.array([[[.1, .8], [.8, .1], [.9, .9], [.95, .95]]])
    for ref in (None, [1, 1]):
        np.testing.assert_array_equal(select_pom(y, 2, reference=ref), [0, 1])
        np.testing.assert_array_equal(select_pom(y, 2, reference=ref, greedy=True), [0, 1])
    more = np.concatenate([y, y.copy(), y.copy()])
    more[1:, 0] = [1., 1.]
    assert select_pom(more, 1).item() == 1
    assert select_pom(y, 1, observed=[[.05, .6]]).item() == 1
    with pytest.raises(ValueError):
        select_pom(y, 5)


def test_pom_box_sampling_preserves_mass_and_truncated_means():
    from libmoon.solver.gradient import pom_gaussian_samples

    # Cutting a standard Gaussian at zero gives two half-normal means.
    args = ([[0., 0.]], [[1., 1.]], [[0., 0.], [1., 1.]])
    y = pom_gaussian_samples(*args, draws=5000, seed=6)
    assert y.shape == (5000, 1, 2)
    np.testing.assert_allclose(np.abs(y), np.sqrt(2 / np.pi))
    assert abs((y > 0).mean() - .5) < .03
    np.testing.assert_array_equal(y, pom_gaussian_samples(*args, draws=5000, seed=6))
    with pytest.raises(ValueError):
        pom_gaussian_samples([[0., 0.]], [[0., 1.]], [[0., 0.]])
