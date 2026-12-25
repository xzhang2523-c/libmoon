"""Small independent box-union oracle; no production HV routines in expectations."""
from itertools import combinations

import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.gradhv_solver import GradHVCore, GradHVSolver, HVMaxSolver
from libmoon.problem.synthetic.vlmop import VLMOP1
from libmoon.util.prefs import get_prefs
from libmoon.solver.gradient.methods.hv_grad.functions_hv_python3 import HyperVolume
from libmoon.solver.gradient.methods.hv_grad.functions_hv_grad_3d import (
    grad_multi_sweep_with_duplicate_handling as gradient,
)


def union_volume(points, reference):
    points = np.asarray(points, dtype=float)
    reference = np.asarray(reference, dtype=float)
    total = 0.0
    for size in range(1, len(points) + 1):
        for subset in combinations(points, size):
            lower = np.max(subset, axis=0)
            total += (-1) ** (size + 1) * np.prod(np.maximum(reference - lower, 0))
    return total


def negative_derivative(points, reference, index, objective):
    plus, minus = points.copy(), points.copy()
    plus[index, objective] += 1e-6
    minus[index, objective] -= 1e-6
    return (union_volume(minus, reference) - union_volume(plus, reference)) / 2e-6


@pytest.mark.parametrize('dimensions', [2, 3, 4, 5])
@pytest.mark.parametrize('seed', range(4))
def test_hv_and_smooth_gradient_against_box_union(dimensions, seed):
    points = np.random.default_rng(920 + seed).uniform(-0.8, 0.8, (5, dimensions))
    reference = np.ones(dimensions)
    expected = union_volume(points, reference)
    assert HyperVolume(tuple(reference)).compute(points.tolist()) == pytest.approx(expected)
    actual = gradient(points.T, reference).T
    for index in range(len(points)):
        for objective in range(dimensions):
            assert actual[index, objective] == pytest.approx(
                negative_derivative(points, reference, index, objective), abs=2e-8
            )


def test_shared_coordinate_points_still_occlude_smooth_point():
    points = np.array([[0.1, 0.2, 0.8], [0.1, 0.8, 0.2], [0.6, 0.4, 0.4]])
    reference = np.ones(3)
    actual = gradient(points.T, reference).T
    # Only the third point is varied: its partial derivatives are well defined.
    for objective in range(3):
        assert actual[2, objective] == pytest.approx(
            negative_derivative(points, reference, 2, objective), abs=1e-9
        )


def test_duplicate_assignment_and_zero_boundary_convention():
    reference = np.ones(2)
    unique = np.array([[0.2, 0.7], [0.6, 0.3]])
    repeated = unique[[0, 1, 0]]
    np.testing.assert_allclose(gradient(repeated.T, reference).T,
                               gradient(unique.T, reference).T[[0, 1, 0]])
    boundary = np.array([[1.0, 0.2], [1.2, 0.1]])
    np.testing.assert_array_equal(gradient(boundary.T, reference), 0)
    assert union_volume(boundary, reference) == 0


@pytest.mark.parametrize('dimensions', [2, 3, 4])
def test_volume_with_duplicates_dominated_exterior_and_boundary_points(dimensions):
    reference = np.ones(dimensions)
    points = np.array([[-0.2] * dimensions, [-0.2] * dimensions,
                       [0.3] * dimensions, [1.2] + [-0.5] * (dimensions - 1),
                       [1.0] + [-0.8] * (dimensions - 1)])
    assert HyperVolume(tuple(reference)).compute(points.tolist()) == pytest.approx(
        union_volume(points, reference)
    )
    assert HyperVolume(tuple(reference)).compute([]) == 0


@pytest.mark.parametrize('value', [-2.0, 0.0])
def test_dynamic_reference_gives_nonpositive_front_room(value):
    weights = HVMaxSolver(1, 2, [value, value]).compute_weights(
        np.full((2, 1), value)
    )
    np.testing.assert_allclose(weights.numpy().ravel(), np.ones(2) / np.sqrt(2), rtol=1e-6)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_public_weights_use_each_front_and_accept_tensor(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    points = torch.tensor([[0.2, 0.3], [0.5, 0.6]], dtype=torch.float64, device=device)
    actual = GradHVCore(2, 2, 'custom', ref_point=[1.0, 1.0]).get_alpha_array(points)
    expected = np.array([[0.7, 0.8], [0.4, 0.5]])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6)


@pytest.mark.integration
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_gradhv_full_workflow_preserves_input_and_reports_final_objectives(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    problem = VLMOP1(n_var=3)
    initial = torch.linspace(-0.7, 0.7, 12, dtype=torch.float64, device=device).reshape(4, 3)
    saved = initial.clone()
    result = GradHVSolver(problem=problem, prefs=get_prefs(4, clip_eps=0.1).to(initial),
                          n_epoch=4, step_size=0.03, tol=1e-8).solve(initial)
    torch.testing.assert_close(initial, saved)
    assert np.isfinite(result['y']).all()
    assert len(result['hv_history']) == 4
    assert not np.allclose(result['x'], saved.cpu().numpy())
    np.testing.assert_allclose(result['y'], problem.evaluate(result['x']), rtol=1e-7, atol=1e-8)
