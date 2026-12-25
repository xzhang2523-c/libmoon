import numpy as np
import pytest
import torch

from libmoon.benchmark import make_solver
from libmoon.solver.gradient import MosTCore, MosTSolver
from libmoon.solver.gradient.methods.most_solver import transport_plan
from libmoon.util import get_problem


@pytest.mark.parametrize("shape", [(4, 2), (5, 3), (2, 7)])
def test_transport(shape):
    cost = np.random.default_rng(42).normal(size=shape)
    plan = transport_plan(cost, tau=0.2)
    assert np.min(plan) >= 0
    np.testing.assert_allclose(plan.sum(0), 1 / shape[1])
    np.testing.assert_allclose(plan.sum(1), 1 / shape[0])
    assert (plan * cost).sum() <= cost.mean() + 1e-10


def test_assignment_ignores_unmatched_objectives():
    core = MosTCore(n_aux=0)
    jac = torch.tensor([[[2.0], [10.0]], [[20.0], [-4.0]]])
    grad = core.get_gradient(jac, torch.ones(2, 1), torch.tensor([[0.0, 5.0], [6.0, 1.0]]))
    np.testing.assert_array_equal(core.plan, np.eye(2) / 2)
    torch.testing.assert_close(grad, torch.tensor([[1.0], [-2.0]]))


def test_mgda_on_active_rows():
    jac = torch.eye(2, dtype=torch.double)[None]
    grad = MosTCore().get_gradient(jac, torch.zeros_like(jac[:, 0]), torch.ones(1, 2))
    torch.testing.assert_close(grad, torch.full_like(grad, 0.25))


def test_few_objectives_are_extended_without_requiring_preferences():
    problem = get_problem("VLMOP1", n_var=2)
    x = torch.tensor([[-0.6, 0.3], [0.1, -0.8], [0.5, -0.2]], dtype=torch.double)
    original = x.clone()
    solver = MosTSolver(problem, n_epoch=6, step_size=0.02, hv_ref=[2.0, 2.0])
    result = solver.solve(x)
    assert result["n_iter"] == 6
    np.testing.assert_array_equal(original, x)
    np.testing.assert_allclose(result["y"], problem.evaluate(result["x"]))
    assert np.abs(np.diff(result["x"], axis=1)).sum() < np.abs(np.diff(x, axis=1)).sum()
    mixtures = solver.core_solver.mixtures
    assert mixtures.shape == (12, 2)
    np.testing.assert_allclose(mixtures.sum(1), 1.0)
    np.testing.assert_array_equal(mixtures[:2], np.eye(2))
    np.testing.assert_array_equal(result["x"], solver.solve(x)["x"])


def test_benchmark_entry_and_invalid_settings():
    problem = get_problem("ZDT1", n_var=3)
    solver = make_solver("most", problem, torch.eye(2), dict(epochs=3, step_size=0.01))
    assert solver.solve(torch.full((2, 3), 0.5))["n_iter"] == 3
    with pytest.raises(ValueError):
        MosTSolver(problem, n_aux=-1)
    with pytest.raises(ValueError):
        transport_plan([[np.nan]])
