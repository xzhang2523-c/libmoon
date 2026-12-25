"""Independent small-set box-union checks for higher-objective minimization HV."""
from itertools import combinations

import numpy as np
import pytest
import torch

from libmoon.metrics import compute_hv


def box_union(points, reference):
    # Inclusion-exclusion is exponential; intentionally only tiny fixtures.
    total = 0.0
    for size in range(1, len(points) + 1):
        for indices in combinations(range(len(points)), size):
            lower = np.max(points[list(indices)], axis=0)
            total += (-1) ** (size + 1) * np.maximum(reference - lower, 0).prod()
    return total


def test_manual_three_dimensional_union():
    points = np.array([[0., 1., 1.], [1., 0., 1.]])
    reference = np.full(3, 2.)
    # Two boxes of volume 2, with overlap volume 1.
    assert box_union(points, reference) == 3.
    assert compute_hv(points, ref_point=reference) == pytest.approx(3.)


@pytest.mark.parametrize('dimension', [3, 4, 5])
@pytest.mark.parametrize('seed', range(5))
def test_exact_union_and_affine_units(dimension, seed):
    rng = np.random.default_rng(seed)
    points = rng.uniform(-1., 1., (5, dimension))
    reference = np.full(dimension, .75)
    expected = box_union(points, reference)
    assert compute_hv(points, ref_point=reference) == pytest.approx(expected, abs=1e-10)
    assert compute_hv(points[::-1], ref_point=reference) == pytest.approx(expected, abs=1e-10)
    # Changing objective units scales volume by the determinant.
    scale = np.arange(1., dimension + 1.)
    shift = np.arange(dimension) - 3.
    assert compute_hv(points * scale + shift, ref_point=reference * scale + shift) == pytest.approx(
        expected * scale.prod(), abs=1e-8
    )


@pytest.mark.parametrize('dimension', [3, 5])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_redundant_boundary_and_tensor_inputs(dimension, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    points = np.zeros((5, dimension))
    points[1] = .5  # Dominated by the first point.
    points[2] = 0.  # Duplicate.
    points[3, 0] = 1.  # Zero-width box.
    points[4, 0] = 2.  # Outside reference, despite other coordinates being good.
    reference = np.ones(dimension)
    tensor = torch.tensor(points, dtype=torch.float64, device=device, requires_grad=True)
    assert box_union(points, reference) == 1.
    assert compute_hv(tensor, ref_point=reference) == pytest.approx(1.)
    assert compute_hv(tensor[3:], ref_point=reference) == 0.
    assert compute_hv(tensor[:0], ref_point=reference) == 0.


@pytest.mark.parametrize('dimension', [3, 5])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_solver_history_matches_observed_decisions(dimension, device):
    from libmoon.problem.synthetic.mop import BaseMOP
    from libmoon.solver.gradient.methods import GradientCallbackSolver

    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    class Quadratics(BaseMOP):
        def __init__(self):
            super().__init__(n_var=dimension, n_obj=dimension,
                             lbound=np.full(dimension, -2.), ubound=np.full(dimension, 2.))
            self.problem_name = 'HVHistoryQuadratics'

        def _evaluate_torch(self, x):
            centers = torch.eye(dimension, dtype=x.dtype, device=x.device)
            return 1. + ((x[:, None, :] - centers) ** 2).sum(dim=2)

        def _evaluate_numpy(self, x):
            return 1. + ((x[:, None, :] - np.eye(dimension)) ** 2).sum(axis=2)

    snapshots = []

    def callback(**inputs):
        snapshots.append(inputs['decisions'].cpu().numpy().copy())
        return torch.einsum('km,kmn->kn', inputs['preferences'], inputs['jacobian'])

    initial = torch.linspace(-.4, .6, 3 * dimension, dtype=torch.float64,
                             device=device).reshape(3, dimension)
    preferences = torch.full((3, dimension), 1. / dimension, dtype=initial.dtype, device=device)
    reference = np.full(dimension, 6.)
    solver = GradientCallbackSolver(Quadratics(), preferences, callback,
        preference_meaning='scalarization_weights', hv_ref=reference,
        step_size=.03, n_epoch=4, tol=None)
    result = solver.solve(initial)
    assert len(snapshots) == len(result['y_history']) == len(result['hv_history']) == 4
    for decisions, recorded_y, recorded_hv in zip(snapshots, result['y_history'], result['hv_history']):
        # Expanded polynomial independently verifies the objective and timing.
        expected_y = 2. + (decisions ** 2).sum(axis=1, keepdims=True) - 2. * decisions
        np.testing.assert_allclose(recorded_y, expected_y, rtol=1e-12, atol=1e-12)
        assert recorded_hv == pytest.approx(box_union(expected_y, reference), rel=1e-10)
    final_y = 2. + (result['x'] ** 2).sum(axis=1, keepdims=True) - 2. * result['x']
    np.testing.assert_allclose(result['y'], final_y, rtol=1e-12, atol=1e-12)
    assert not np.allclose(result['y'], result['y_history'][-1])
