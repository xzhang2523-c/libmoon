"""Certify the returned coefficient representation or reject it explicitly."""
import re

import numpy as np
import pytest
import torch
from cvxopt import matrix

from libmoon.solver.gradient.methods import pmgda_solver as pm
from libmoon.solver.gradient.methods.core.lp_validation import validate_lp_solution


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return request.param


def assert_numerical_refusal(error):
    assert re.search(r'numerical|reconstruct|precision|conditioning|coefficient|'
                     r'overflow|underflow|nonfinite|represent', str(error), re.I)


def test_float32_tangent_direction_after_cast(device):
    j = torch.tensor([[1., 1.], [3. + 2.**-22, 3.]], dtype=torch.float32, device=device)
    c = torch.tensor([1., -float(np.float32(1./3.))], dtype=j.dtype, device=device)
    try:
        alpha = pm.prediction_coefficients(j, c)
    except RuntimeError as error:
        assert_numerical_refusal(error)
        return
    expected = torch.tensor([.184615382668535, -.676923084456540],
                            dtype=torch.float64, device=device)
    g = c.double() @ j.double()
    for direction in (-alpha.double() @ j.double(), (-alpha @ j).double(),
                      (-(alpha[:, None] * j).sum(dim=0)).double()):
        assert torch.isfinite(direction).all()
        assert abs(float((g / torch.linalg.vector_norm(g)) @ direction)) <= 2e-5
        assert float(torch.max(j.double() @ direction)) <= 2e-5
        torch.testing.assert_close(direction, expected, atol=2e-5, rtol=2e-5)


def test_nonzero_tangent_is_not_dropped_by_norm_underflow(device, monkeypatch):
    j = torch.tensor([[1., 1.], [1., 1.], [0., 1.]], dtype=torch.float64, device=device)
    c = torch.tensor([1., -1., 1e-200], dtype=j.dtype, device=device)
    # The same exact optimum in either Gram problem isolates preprocessing;
    # this is a certificate test, not a claim about native QP convergence.
    monkeypatch.setattr(pm.solvers, 'qp', lambda *a, **k: {
        'status': 'optimal', 'x': matrix([0., 0., 1.])})
    try:
        alpha = pm.prediction_coefficients(j, c)
    except RuntimeError as error:
        assert_numerical_refusal(error)
        return
    torch.testing.assert_close(-alpha @ j, torch.zeros(2, dtype=j.dtype, device=device),
                               atol=1e-8, rtol=0.)


def test_correction_coefficients_are_finite_or_rejected(device):
    c = torch.tensor([3e38, 3e38], dtype=torch.float32, device=device)
    norms = torch.tensor([1., 1., .1], dtype=c.dtype, device=device)
    try:
        alpha = pm.get_pmgda_DWA_coeff(np.array([.025, .025, .95]), c, norms, 2)
    except RuntimeError as error:
        assert_numerical_refusal(error)
        return
    assert torch.isfinite(alpha).all()


@pytest.mark.parametrize('tolerance', [float('nan'), float('inf'), -1.])
def test_lp_certificate_rejects_invalid_tolerance(tolerance):
    with pytest.raises(ValueError, match='finite and nonnegative'):
        validate_lp_solution([2.], 1, [[1.]], [1.], np.empty((0, 1)), [], tolerance=tolerance)


@pytest.mark.parametrize('status', ['optimal', 'primal infeasible'])
def test_qp_does_not_restart_false_optimal_or_infeasible(monkeypatch, status):
    calls = []

    def backend(*args, **kwargs):
        calls.append(1)
        # Simplex-feasible, but a genuine nonzero optimality gap.
        return {'status': status, 'x': matrix([1., 0., 0.])}

    monkeypatch.setattr(pm.solvers, 'qp', backend)
    with pytest.raises(RuntimeError):
        pm.prediction_coefficients(torch.eye(3, dtype=torch.float64),
                                   torch.tensor([1., -1., 0.], dtype=torch.float64))
    assert len(calls) == 1


def test_correction_checks_direction_after_coefficient_conversion(monkeypatch):
    # An actual ordinary correction LP still runs; isolate a silently corrupted
    # finite helper result to ensure LP feasibility alone cannot accept it.
    monkeypatch.setattr(pm, 'get_pmgda_DWA_coeff', lambda *a: torch.zeros(2, dtype=torch.float64))
    with pytest.raises(RuntimeError, match='reconstruct the certified direction'):
        pm.solve_pmgda(torch.eye(2, dtype=torch.float64), np.array([1., 0.]), 1., .01, .5)
