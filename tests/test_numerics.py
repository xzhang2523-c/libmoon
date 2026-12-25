"""Regression checks against analytic values and independent implementations."""

import numpy as np
import pytest
import torch

from libmoon.util import get_problem
from libmoon.util.constant import get_agg_func
from libmoon.util.gradient import get_moo_Jacobian, get_moo_Jacobian_batch
from libmoon.util.scalarization import cosmos, invagg, pbi, soft_tche, tche
from libmoon.util.synthetic import synthetic_init


@pytest.mark.parametrize("backend", [np.asarray, torch.tensor])
def test_tchebycheff_value_and_reference_point(backend):
    # max(0.2 * (3 - 1), 0.8 * (2 - 1)) = 0.8
    result = tche(backend([[3.0, 2.0]]), backend([[0.2, 0.8]]), z=1)
    assert float(result[0]) == pytest.approx(0.8)


def test_tchebycheff_gradient_includes_preference_weight():
    objectives = torch.tensor([[3.0, 2.0]], dtype=torch.float64, requires_grad=True)
    tche(objectives, torch.tensor([[0.2, 0.8]], dtype=torch.float64), z=1).sum().backward()
    torch.testing.assert_close(objectives.grad, torch.tensor([[0.0, 0.8]], dtype=torch.float64))


@pytest.mark.parametrize("name", ["ls", "tche", "mtche", "softtche", "softmtche", "pbi", "cosmos"])
def test_documented_scalarization_names(name):
    assert callable(get_agg_func(name))


@pytest.mark.parametrize("func", [pbi, cosmos, invagg])
def test_numpy_and_torch_scalarizations_agree(func):
    objectives = np.array([[0.1, 0.3], [0.5, 0.2]])
    preferences = np.array([[0.2, 0.8], [0.7, 0.3]])
    expected = func(torch.tensor(objectives), torch.tensor(preferences)).numpy()
    np.testing.assert_allclose(func(objectives, preferences), expected, rtol=1e-12)


def test_smooth_tchebycheff_does_not_overflow():
    objectives = np.array([[1000.0, 2000.0]])
    preferences = np.array([[0.2, 0.8]])
    expected = soft_tche(torch.tensor(objectives), torch.tensor(preferences)).numpy()
    np.testing.assert_allclose(soft_tche(objectives, preferences), expected)


@pytest.mark.parametrize("name", ["ZDT1", "ZDT2", "ZDT3", "ZDT4", "ZDT6", "DTLZ1", "DTLZ2", "DTLZ3", "DTLZ4", "VLMOP1", "VLMOP2"])
def test_problem_backends_and_bounds(name):
    problem = get_problem(name, n_var=7)
    assert np.shape(problem.lbound) == (7,)
    assert np.shape(problem.ubound) == (7,)
    x = np.random.default_rng(42).uniform(0.1, 0.9, (4, 7))
    np.testing.assert_allclose(problem.evaluate(x), problem.evaluate(torch.tensor(x)).numpy(), rtol=1e-10, atol=1e-10)
    assert problem.problem_name == name


def test_zdt1_matches_independent_reference():
    from pymoo.problems import get_problem as pymoo_problem
    x = np.array([[0.25, 0.5, 0.5], [0.81, 0.2, 0.8]])
    problem = get_problem("ZDT1", n_var=3)
    np.testing.assert_allclose(problem.evaluate(x), pymoo_problem("zdt1", n_var=3).evaluate(x))


@pytest.mark.parametrize("name", ["ZDT1", "regression"])
def test_problem_creation_does_not_reset_global_numpy_seed(name):
    np.random.seed(123)
    expected = np.random.random(4)
    np.random.seed(123)
    get_problem(name)
    np.testing.assert_array_equal(np.random.random(4), expected)


def test_synthetic_initialization_respects_engineering_bounds():
    problem = get_problem("RE21")
    x = synthetic_init(problem, torch.tensor([[0.2, 0.8], [0.8, 0.2]]))
    assert torch.all(x >= torch.as_tensor(problem.lbound))
    assert torch.all(x <= torch.as_tensor(problem.ubound))


def test_jacobian_ignores_and_preserves_existing_gradients():
    x = torch.tensor([2.0, 3.0], requires_grad=True)
    y = torch.stack((x.square().sum(), x.prod()))
    x.grad = torch.tensor([10.0, 20.0])
    result = get_moo_Jacobian(x, y, 2)
    torch.testing.assert_close(result, torch.tensor([[4.0, 6.0], [3.0, 2.0]]))
    torch.testing.assert_close(x.grad, torch.tensor([10.0, 20.0]))


def test_batched_jacobian_with_coupled_rows_and_nonleaf_input():
    leaf = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    x = 2 * leaf
    y = torch.stack((x.square().sum(dim=1), x.sum(dim=1) + x.sum()), dim=1)
    expected = torch.tensor([[[4.0, 8.0], [2.0, 2.0]], [[12.0, 16.0], [2.0, 2.0]]])
    torch.testing.assert_close(get_moo_Jacobian_batch(x, y, 2), expected)
    assert leaf.grad is None


def test_three_objective_mgda_returns_tensor_on_input_device():
    from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
    jacobian = torch.eye(3, dtype=torch.float64)
    weights = solve_mgda(jacobian)
    assert isinstance(weights, torch.Tensor)
    assert weights.dtype == jacobian.dtype
    torch.testing.assert_close(weights, torch.full((3,), 1 / 3, dtype=torch.float64), atol=1e-6, rtol=1e-6)
