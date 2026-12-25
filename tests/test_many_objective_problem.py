"""Many-objective factory, analytical reference sets and differentiable evaluation."""

import numpy as np
import pytest
import torch

from libmoon.problem import ManyObjective
from libmoon.util import get_problem


@pytest.mark.parametrize("name", ["DTLZ1", "DTLZ2", "DTLZ3", "DTLZ4", "MaF1"])
@pytest.mark.parametrize("m", [3, 5, 10, 15])
def test_scalable_front_and_derivatives(name, m):
    problem = ManyObjective(name, n_obj=m)
    assert problem.n_var == m + (4 if name == "DTLZ1" else 9)
    x = np.random.default_rng(9).uniform(0.1, 0.9, (7, problem.n_var))
    tensor = torch.tensor(x, requires_grad=True)
    output = problem.evaluate(tensor)
    assert output.shape == (7, m)
    np.testing.assert_allclose(output.detach(), problem.evaluate(x), atol=1e-12)
    grad = torch.autograd.grad(output.sum(), tensor)[0]
    assert grad.shape == tensor.shape and torch.isfinite(grad).all()
    x[:, m - 1 :] = 0.5
    front = problem.get_pf(53)
    assert front.shape == (53, m)
    np.testing.assert_array_equal(front, problem.get_pf(53))
    np.testing.assert_array_equal(front[:m], problem.get_pf(m))
    for y in (front, problem.evaluate(x)):
        assert np.all(y >= 0)
        if name == "DTLZ1":
            np.testing.assert_allclose(y.sum(1), 0.5)
        elif name == "MaF1":
            np.testing.assert_allclose(y.sum(1), m - 1)
        else:
            np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1.0)


def test_factory_defaults_and_invalid_requests():
    assert get_problem("DTLZ2").n_var == 10
    assert get_problem("DTLZ2").n_obj == 3
    assert get_problem("DTLZ2", n_obj=2).n_obj == 2
    assert get_problem("ManyObjective").n_obj == 5
    assert get_problem("DTLZ1", n_obj=15).n_var == 19
    assert get_problem("MAF1", n_obj=10, n_var=25).n_var == 25
    assert get_problem("MaF1", n_obj=5).get_pf(5).shape == (5, 5)
    with pytest.raises(ValueError):
        get_problem("VLMOP2", n_obj=8)
    with pytest.raises(ValueError):
        ManyObjective("DTLZ2", n_obj=5, n_var=4)
    with pytest.raises(ValueError):
        ManyObjective().get_pf(2)
    with pytest.raises(ValueError):
        ManyObjective(n_obj=2)
    with pytest.raises(ValueError):
        ManyObjective("ZDT1")
