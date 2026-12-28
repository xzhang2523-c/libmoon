"""Regression fixtures from Xi-L/STCH-Set 945dafad (CPU, seed 7)."""

import numpy as np
import pytest
import torch

from libmoon.problem.many_objective import ManyObjective
from libmoon.solver.gradient import stch_set_loss
from libmoon.util import get_problem


@pytest.mark.parametrize("name, golden", [
    ("quadratic_func", [0.2111767, 0.9382359, 0.2739665, 0.4953666, 0.00459366, 1.8539268, 0.7445577]),
    ("mixed_linear_regression", [1.0533115, 3.0620298, 0.3715195, 0.3900673, 0.3122981, 0.09043365, 0.0250677]),
    ("mixed_nonlinear_regression", [23.99284, 283.53305, 53.66501, 5.34032, 1.8650193, 15.0705, 26.563]),
])
def test_reference_and_gradients(name, golden):
    before = torch.random.get_rng_state()
    p = get_problem(name, seed=7, n_dim=3, n_obj=7)
    assert isinstance(p, ManyObjective)
    assert torch.equal(before, torch.random.get_rng_state())
    x = torch.linspace(-0.5, 0.7, 3 * p.n_var).view(3, -1)
    y = p.evaluate(x)
    assert y.shape == (3, 7)
    np.testing.assert_allclose(y[0], golden, rtol=1e-4)
    np.testing.assert_allclose(p.evaluate(x.numpy()), y)
    assert not torch.equal(y, get_problem(name, seed=8, n_dim=3, n_obj=7).evaluate(x))
    z = x.double().requires_grad_()
    grad, = torch.autograd.grad(stch_set_loss(p.evaluate(z)), z)
    assert torch.isfinite(grad).all() and grad.norm() > 0
    with pytest.raises(NotImplementedError):
        p.get_pf()
    with pytest.raises(ValueError, match="reference front"):
        get_problem(name, normalize=True)


def test_paper_protocol_and_structure():
    p = ManyObjective("mixed_nonlinear_regression", protocol="paper", n_hidden=3, n_dim=2, n_obj=13)
    x = torch.randn(4, 13, dtype=torch.double)
    w, a, b, c = p.unpack(x)
    expected = (a[:, :, None] * (w @ p.features.double().T + b[:, :, None]).relu()).sum(1) + c
    expected = 0.5 * ((expected - p.targets).square() + 0.01 * x.square().sum(1, keepdim=True))
    torch.testing.assert_close(p.evaluate((w, a, b, c)), expected)
    torch.testing.assert_close(p.pack(p.unpack(x)), x)
    assert get_problem("quadratic_func").n_obj == 128
    assert get_problem("mixed_linear_regression").n_obj == 1000
    assert get_problem("mixed_nonlinear_regression").n_var == 121
    with pytest.raises(ValueError):
        get_problem("mixed_nonlinear_regression", n_dim=2, n_var=9)
    with pytest.raises(TypeError):
        get_problem("DTLZ2", n_hidden=2)


def test_set_loss_is_smooth_max_of_column_minima():
    f = torch.tensor([[1., 5., 7.], [3., 2., 6.]], dtype=torch.double, requires_grad=True)
    torch.testing.assert_close(stch_set_loss(f, 0.001), f[1, 2])
    assert torch.autograd.gradcheck(stch_set_loss, (f,))
    with pytest.raises(ValueError):
        stch_set_loss(f, 0)
