"""Independent simplex active-set oracle and MGDA degeneracy regressions."""
import itertools

import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda, solve_mgda_analy


def reference_direction(jac):
    """Enumerate simplex faces and solve their equality KKT systems with NumPy."""
    gram = jac @ jac.T
    m = len(jac)
    candidates = []
    for size in range(1, m + 1):
        for face in itertools.combinations(range(m), size):
            q = gram[np.ix_(face, face)]
            system = np.block([[q, -np.ones((size, 1))],
                               [np.ones((1, size)), np.zeros((1, 1))]])
            solution = np.linalg.lstsq(system, np.r_[np.zeros(size), 1.], rcond=None)[0]
            if np.linalg.norm(system @ solution - np.r_[np.zeros(size), 1.]) > 1e-8:
                continue
            weights = np.zeros(m)
            weights[list(face)] = solution[:-1]
            if weights.min() >= -1e-10 and (gram @ weights - solution[-1]).min() >= -1e-9:
                direction = weights @ jac
                candidates.append((direction @ direction, direction))
    assert candidates, 'Reference problem has no feasible KKT solution'
    return min(candidates, key=lambda item: item[0])[1]


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return request.param


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('scale', [1e-30, 1., 1e30])
@pytest.mark.parametrize('m', [2, 3, 5])
def test_random_direction_matches_independent_kkt(device, dtype, scale, m):
    original = np.random.default_rng(710+m).normal(size=(m, 7))
    jac = torch.tensor(original*scale, dtype=dtype, device=device)
    weights = solve_mgda(jac)
    assert weights.shape == (m,) and weights.dtype == dtype and weights.device == jac.device
    alpha = weights.detach().cpu().double().numpy()
    normalized = jac.detach().cpu().double().numpy()/scale
    assert np.isfinite(alpha).all() and alpha.min() >= -1e-7
    assert alpha.sum() == pytest.approx(1., abs=2e-7)
    direction = alpha @ normalized
    np.testing.assert_allclose(direction, reference_direction(normalized), atol=2e-5, rtol=2e-5)
    assert (normalized @ direction - direction @ direction).min() >= -2e-5


@pytest.mark.parametrize('rows', [
    [[0., 0.], [0., 0.]], [[0., 0.], [1., 2.]],
    [[1., 2.], [1., 2.]], [[1., 2.], [-1., -2.]],
    [[1., 0.], [2., 0.]], [[2., 0.], [1., 0.]],
    [[1., 0.], [1., 0.], [0., 2.]],
])
def test_degenerate_and_boundary_directions(device, rows):
    jac = torch.tensor(rows, device=device, dtype=torch.float64)
    alpha = solve_mgda(jac).cpu().numpy()
    np.testing.assert_allclose(alpha @ np.array(rows), reference_direction(np.array(rows)), atol=2e-5)


@pytest.mark.parametrize('m', [2, 3])
@pytest.mark.parametrize('value', [float('inf'), float('nan')])
def test_nonfinite_on_every_branch(device, m, value):
    jac = torch.eye(m, device=device)
    jac[0, 0] = value
    with pytest.raises(ValueError, match='finite'):
        solve_mgda(jac)


def test_numpy_analytic_extreme_scale():
    alpha = solve_mgda_analy(np.array([1e200, 0.]), np.array([0., 2e200]))
    np.testing.assert_allclose(alpha.numpy(), [.8, .2], atol=1e-7)


def test_single_objective_and_input_contract(device):
    jac = torch.tensor([[2., -3.]], device=device, dtype=torch.float64)
    torch.testing.assert_close(solve_mgda(jac), torch.ones(1, device=device, dtype=jac.dtype))
    jac[0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        solve_mgda(jac)


@pytest.mark.parametrize('jac', [torch.empty(0, 2), torch.empty(2, 0), torch.ones(2),
                                torch.ones(2, 2, 1), torch.ones(2, 2, dtype=torch.int64)])
def test_malformed_jacobian_is_rejected(jac):
    with pytest.raises(ValueError):
        solve_mgda(jac)


def test_analytic_vector_contract():
    for a, b in [(np.ones((2, 2)), np.ones((2, 2))), (np.ones(2), np.ones(3)),
                 (np.array([]), np.array([]))]:
        with pytest.raises(ValueError, match='vectors'):
            solve_mgda_analy(a, b)
