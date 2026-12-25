"""Regression tests staged for integration with the MGDA scale fix."""
import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda, solvers


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return request.param


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('scale', [1e-12, 1e-5, 1., 1e12])
@pytest.mark.parametrize('m', [3, 5])
def test_unequal_orthogonal_common_scale(device, dtype, scale, m):
    norms = np.arange(1, m+1, dtype=float)
    exact = 1/norms**2
    exact /= exact.sum()
    jac = torch.diag(torch.tensor(norms, device=device, dtype=dtype))*scale
    weights = solve_mgda(jac)
    assert weights.device == jac.device and weights.dtype == jac.dtype
    np.testing.assert_allclose(weights.cpu().numpy(), exact, atol=1e-5, rtol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_zero_and_opposite_directions(device, dtype):
    zero = torch.zeros(3, 2, dtype=dtype, device=device)
    torch.testing.assert_close(solve_mgda(zero), torch.full((3,), 1/3, dtype=dtype, device=device))
    jac = torch.tensor([[1., 0], [-1., 0], [0, 2.]], dtype=dtype, device=device)
    assert torch.linalg.vector_norm(solve_mgda(jac)@jac).item() < 1e-5


@pytest.mark.parametrize('invalid', [float('nan'), float('inf')])
def test_nonfinite_rejected(device, invalid):
    jac = torch.eye(3, device=device)
    jac[0, 0] = invalid
    with pytest.raises(ValueError, match='finite'):
        solve_mgda(jac)


def test_qp_failure_and_global_options(monkeypatch):
    before = dict(solvers.options)
    solve_mgda(torch.eye(3, dtype=torch.float64))
    assert dict(solvers.options) == before
    monkeypatch.setattr(solvers, 'qp', lambda *a, **kw: {'status': 'unknown'})
    with pytest.raises(RuntimeError, match='QP failed'):
        solve_mgda(torch.eye(3))
