"""Original-formula accuracy when Gram/adjustment rounding changes Ca's sign."""
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.epo_solver import EPOCore, EPO_LP


def direct_ca(losses, weights, jacobian, digits=800, gram_input=False):
    # Independently use the original uncentered log(m*p)-mu formula. No call to
    # the product's centered arithmetic, precision selector or LP builder.
    with localcontext() as context:
        context.prec = digits
        r = [Decimal.from_float(float(v)) for v in weights]
        weighted = [Decimal.from_float(float(v)) * w for v, w in zip(losses, r)]
        p = [v / sum(weighted) for v in weighted]
        logs = [(Decimal(len(p)) * v).ln() for v in p]
        gap = sum(v * log for v, log in zip(p, logs))
        adjustment = [w * (log - gap) for w, log in zip(r, logs)]
        j = [[Decimal.from_float(float(v)) for v in row] for row in jacobian]
        gram = j if gram_input else [[sum(x * y for x, y in zip(row, other))
                                     for other in j] for row in j]
        return np.array([float(sum(v * a for v, a in zip(row, adjustment))) for row in gram])


@pytest.mark.parametrize('case', [0, 1])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_saved_cancellation_input_matches_original_formula_and_lp(case, device):
    with np.load(Path(__file__).parent / f'fixtures/epo_cancellation_accuracy/case-{case}.npz') as data:
        j, f, p = [data[key] for key in ('jacobian', 'losses', 'preference')]
        prefs = torch.tensor(p[None], dtype=torch.float64, device=device)
        core = EPOCore(j.shape[1], prefs)
        alpha = core.get_alpha(torch.tensor(j, dtype=torch.float64, device=device),
                               torch.tensor(f, dtype=torch.float64, device=device), 0)
        assert alpha.device.type == device and alpha.dtype == torch.float64
        values = alpha.cpu().numpy()
        lp = core.epo_lp_arr[0]
        assert lp.last_move == 'bal' and lp.last_status == 'optimal'
        assert lp.fallback_count == 0
        assert lp.last_construction_precision['arithmetic'] == 'decimal'
        expected = direct_ca(f, 1 / p, j)
        np.testing.assert_allclose(lp.Ca.value / np.abs(expected), np.sign(expected), rtol=1e-12, atol=0.)
        assert np.max(data['a'] @ values - data['b']) <= 1e-7
        assert abs(data['c'] @ values - float(data['optimum'])) <= 1e-7
        if case == 1:
            assert abs(data['c'] @ data['old_alpha'] - float(data['optimum'])) > 1e-4
            np.testing.assert_array_equal(values, [0., 1., 0.])


@pytest.mark.parametrize('case', [0, 1])
def test_explicit_float_gram_is_distinct_from_reconstructing_jacobian(case):
    with np.load(Path(__file__).parent / f'fixtures/epo_cancellation_accuracy/case-{case}.npz') as data:
        j, f, p = [data[key] for key in ('jacobian', 'losses', 'preference')]
    gram = j @ j.T
    lp = EPO_LP(3, j.shape[1], 1 / p)
    alpha = lp.get_alpha(f, gram, C=True)
    expected = direct_ca(f, 1 / p, gram, gram_input=True)
    np.testing.assert_allclose(lp.Ca.value / np.abs(expected), np.sign(expected), rtol=1e-12, atol=0.)
    if case == 0:
        assert lp.Ca.value[0] > 0  # The supplied rounded matrix is a different input.
        np.testing.assert_array_equal(alpha, [1., 0., 0.])


def test_small_jacobian_gram_is_scaled_before_float_underflow():
    lp = EPO_LP(3, 3, np.ones(3))
    alpha = lp.get_alpha(np.array([2., 1., .5]), np.eye(3) * 1e-200)
    np.testing.assert_array_equal(alpha, [1., 0., 0.])
    assert lp.last_construction_precision['arithmetic'] == 'decimal'
    assert np.isfinite(lp.last_lp_data['objective']).all()
    # q=(1,1/2,1/4) gives a proportional to (4,-3,-10).
    np.testing.assert_allclose(lp.last_lp_data['objective'], [-.4, .3, 1.], rtol=0., atol=1e-15)
