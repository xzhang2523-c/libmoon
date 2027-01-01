"""Numerical, operation-count and row-coupling contracts for Jacobians and MGDA."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

import libmoon as lm
from libmoon.util.gradient import get_moo_Jacobian_batch as jac, jacobian_backend_for
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda, solve_mgda_batch


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", ["ZDT1", "VLMOP2", "DTLZ2"])
def test_independent_backends_and_call_count(device, dtype, name):
    problem = lm.problem(name, n_var=7)
    root = torch.linspace(.05, .95, 35, device=device, dtype=dtype).requires_grad_()
    x = root.reshape(5, 7)
    y = problem.evaluate(x)
    root.grad = torch.ones_like(root)
    with patch("torch.autograd.grad", wraps=torch.autograd.grad) as calls:
        exact = jac(x, y, problem.n_obj)
        assert calls.call_count == len(x) * problem.n_obj
        calls.reset_mock()
        actual = jac(x, y, problem.n_obj, problem=problem)
        assert calls.call_count == problem.n_obj
    torch.testing.assert_close(actual, exact)
    functional = jac(x, y, problem.n_obj, jacobian_backend="torch_func", problem=problem)
    torch.testing.assert_close(functional, exact)
    assert not functional.requires_grad
    torch.testing.assert_close(root.grad, torch.ones_like(root))
    assert torch.isfinite(torch.autograd.grad(y.sum(), root)[0]).all()


def test_coupling_preserves_diagonal():
    class Coupled(type(lm.problem("VLMOP2"))):
        def evaluate(self, x):
            return x + x.mean(0)

    p = Coupled(n_var=2)
    x = torch.ones(4, 2, requires_grad=True)
    y = p.evaluate(x)
    expected = 1.25 * torch.eye(2).expand(4, 2, 2)
    torch.testing.assert_close(jac(x, y, 2, problem=p), expected)
    assert jacobian_backend_for(p) == "exact_diagonal"
    for fast in ("batched", "torch_func"):
        with pytest.raises(ValueError, match="independent"):
            jac(x, y, 2, jacobian_backend=fast, problem=p)
    overridden = lm.problem("ZDT1")
    overridden.evaluate = p.evaluate
    assert jacobian_backend_for(overridden) == "exact_diagonal"
    with pytest.raises(ValueError, match="Unknown"):
        jac(x, y, 2, jacobian_backend="vector")
    with pytest.raises(ValueError, match="nonempty"):
        jac(x, y, 3)
    assert lm.minimize(p, x_init=x, steps=2)["jacobian_backend"] == "exact_diagonal"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("m", [1, 2, 3, 5])
def test_batched_mgda_optimality(device, dtype, m):
    generator = torch.Generator().manual_seed(17)
    j = torch.randn(6, m, 9, dtype=dtype, generator=generator).to(device)
    j[0] = 0
    j[1] = j[1, 0].clone()
    j[2, 0] = 0
    j[3] *= 1e-30
    j[4] *= 1e30
    alpha = solve_mgda_batch(j)
    assert alpha.shape == (6, m) and alpha.dtype == dtype and alpha.device == j.device
    torch.testing.assert_close(alpha.sum(1), torch.ones_like(alpha[:, 0]))
    assert (alpha >= 0).all()
    # Check the simplex KKT inequalities independently, without an LP solver.
    for row, a in zip(j, alpha):
        z = row.cpu().double().numpy()
        z = z / (np.abs(z).max() or 1.)
        d = a.cpu().double().numpy() @ z
        assert (z @ d - d @ d).min() >= -3e-6
        np.testing.assert_allclose(d, solve_mgda(row).double().cpu().numpy() @ z, atol=3e-6)


def test_mgda_batch_input_checks():
    for x in (torch.zeros(0, 2, 1), torch.ones(2), torch.ones(1, 2, 1, dtype=torch.int32),
              torch.full((1, 2, 1), torch.inf)):
        with pytest.raises(ValueError):
            solve_mgda_batch(x)


def test_mgda_solver_fixed_start_and_legacy_name():
    from libmoon.solver.gradient import MGDASolver, MGDAUBSolver
    problem = lm.problem("VLMOP2", n_var=3)
    x = torch.tensor([[.25, .4, .7], [.2, -.6, -.7]], dtype=torch.float64)
    prefs = torch.ones_like(x[:, :2])
    old = MGDAUBSolver(problem, prefs, n_epoch=5, jacobian_backend="exact_diagonal").solve(x)
    for backend in ("auto", "batched", "torch_func"):
        new = MGDASolver(problem, prefs, n_epoch=5, jacobian_backend=backend).solve(x)
        np.testing.assert_allclose(new["x"], old["x"], rtol=0., atol=1e-13)
