import numpy as np
import pytest
import torch
from pymoo.problems import get_problem as reference_problem

from libmoon.util.problems import get_problem

BENCHMARKS = ["ZDT1", "ZDT2", "ZDT3", "ZDT4", "ZDT6", "DTLZ1", "DTLZ2", "DTLZ3", "DTLZ4"]
PROBLEMS = BENCHMARKS + ["VLMOP1", "VLMOP2", "MAF1"]


@pytest.mark.parametrize("name", PROBLEMS)
@pytest.mark.parametrize("n_var", [5, 10])
def test_problem_bounds_and_numpy_torch_agree(name, n_var):
    problem = get_problem(name, n_var=n_var)
    assert np.shape(problem.lbound) == (n_var,)
    assert np.shape(problem.ubound) == (n_var,)
    x = np.random.uniform(0.2, 0.8, (4, n_var))
    expected = problem.evaluate(x)
    tensor = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    actual = problem.evaluate(tensor)
    assert actual.shape == (4, problem.n_obj)
    np.testing.assert_allclose(actual.detach(), expected, rtol=1e-8, atol=1e-8)
    actual.sum().backward()
    assert torch.isfinite(tensor.grad).all()
    assert np.isfinite(expected).all()


@pytest.mark.parametrize("name", BENCHMARKS)
def test_objectives_against_independent_pymoo_reference(name):
    problem = get_problem(name, n_var=10)
    kwargs = {"n_var": 10}
    if name.startswith("DTLZ"):
        kwargs["n_obj"] = 3
    if name == "DTLZ4":
        kwargs["alpha"] = problem.alpha
    reference = reference_problem(name.lower(), **kwargs)
    x = np.random.uniform(0.15, 0.85, (8, 10))
    np.testing.assert_allclose(problem.evaluate(x), reference.evaluate(x), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("name", ["RE21", "RE22", "RE23", "RE24", "RE25", "RE31", "RE37", "RE41", "RE42"])
def test_engineering_problems_evaluate_finite(name):
    problem = get_problem(name)
    lo, hi = np.asarray(problem.lbound), np.asarray(problem.ubound)
    x = np.tile(lo + 0.37 * (hi - lo), (3, 1))
    tensor = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    result = problem.evaluate(tensor)
    assert result.shape == (3, problem.n_obj)
    assert torch.isfinite(result).all()
    np.testing.assert_allclose(result.detach(), problem.evaluate(x), rtol=2e-6, atol=1e-6)
    result.sum().backward()
    assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


@pytest.mark.parametrize("name", ["RE23", "RE24", "RE25", "RE31", "RE41", "RE42"])
def test_engineering_gradients_match_finite_differences(name):
    problem = get_problem(name)
    lo, hi = np.asarray(problem.lbound), np.asarray(problem.ubound)
    x = torch.tensor((lo + 0.371 * (hi - lo))[None, :], requires_grad=True)
    assert torch.autograd.gradcheck(problem.evaluate, (x,), eps=1e-5, atol=1e-3, rtol=1e-3)


def test_zdt1_known_off_front_value():
    np.testing.assert_allclose(get_problem("ZDT1", 3).evaluate(np.array([[0.25, 0.5, 0.5]])),
                               [[0.25, 5.5 * (1 - np.sqrt(0.25 / 5.5))]])


def test_bad_problem_input_is_rejected():
    with pytest.raises(ValueError):
        get_problem("ZDT1").evaluate([1, 2])
    with pytest.raises(KeyError):
        get_problem("missing")
