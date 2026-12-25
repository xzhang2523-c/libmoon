"""EPO construction checked against the original formula at 120-digit precision.

These tests construct the LP independently and use SciPy/HiGHS, not the product's
constraint builder or residual certificate. All inputs and LP solves use CPU.
"""
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.optimize import linprog

from libmoon.solver.gradient.methods.epo_solver import EPO_LP, adjustments


def reference_adjustment(losses, weights):
    """Direct paper formula, preserving the actual binary float inputs."""
    with localcontext() as context:
        context.prec = 120
        r = [Decimal.from_float(float(value)) for value in weights]
        weighted = [Decimal.from_float(float(loss)) * weight
                    for loss, weight in zip(losses, r)]
        if all(value == weighted[0] for value in weighted):
            # This exact identity also avoids representing 1/3 or 1/5 in a
            # finite decimal context in the independent LP construction.
            return 0., np.zeros(len(losses)), weighted
        mass = sum(weighted)
        probability = [value / mass for value in weighted]
        logs = [(Decimal(len(probability)) * value).ln() for value in probability]
        gap = sum(value * log for value, log in zip(probability, logs))
        a = np.array([float(weight * (log - gap)) for weight, log in zip(r, logs)])
    return float(gap), a, weighted


def reference_lp(losses, weights, jacobian, eps=1e-4, relax=False):
    gap, adjustment, weighted = reference_adjustment(losses, weights)
    gram = jacobian @ jacobian.T
    ca = gram @ adjustment
    m = len(losses)
    if gap > eps:
        active = np.ones(m, dtype=bool)
        rhs = np.zeros(m)
        if (ca > 0).any():
            active[ca > 0] = False
            rhs = ca.copy()
            rhs[ca > 0] = 0
            largest = np.array([value == max(weighted) for value in weighted])
            active[largest] = True
            rhs[largest] = 0
        matrix, bound, objective = -gram[active], -rhs[active], -ca
        branch = 'bal'
    else:
        matrix, bound, objective = -gram, np.zeros(m), -gram.sum(axis=0)
        if not relax:
            matrix = np.vstack([matrix, -ca])
            bound = np.r_[bound, -min(ca.max(), 0.)]
        branch = 'dom'
    row_scale = np.maximum(np.max(np.abs(matrix), axis=1), np.abs(bound))
    row_scale[row_scale == 0] = 1.
    matrix, bound = matrix / row_scale[:, None], bound / row_scale
    objective = objective / (np.max(np.abs(objective)) or 1.)
    result = linprog(objective, A_ub=matrix, b_ub=bound,
                     A_eq=np.ones((1, m)), b_eq=[1.], bounds=(0., None), method='highs')
    assert result.success, result.message
    return result, matrix, bound, objective, branch


def balanced_inputs(m, exponent=0):
    # Power-of-two rescaling preserves equality of the actual binary products,
    # including the original (.2,.8)*(5,1.25) regression within the vector.
    losses = np.ldexp(.2 * np.exp2(2 * np.arange(m)), exponent)
    weights = 5. * np.exp2(-2 * np.arange(m))
    return losses, weights


@pytest.mark.parametrize('m', [2, 3, 5])
@pytest.mark.parametrize('exponent', [-900, 0, 900])
@pytest.mark.parametrize('scaled', [False, True])
@pytest.mark.parametrize('relax', [False, True])
def test_exact_balance_has_zero_adjustment_and_unique_dominance_optimum(m, exponent, scaled, relax):
    losses, weights = balanced_inputs(m, exponent)
    gap, expected_a, products = reference_adjustment(losses, weights)
    assert all(value == products[0] for value in products)
    _, actual_gap, actual_a = adjustments(losses, weights)
    assert actual_gap == 0.
    np.testing.assert_array_equal(actual_a, np.zeros(m))
    assert gap == 0.
    np.testing.assert_array_equal(expected_a, np.zeros(m))
    jacobian = np.diag(np.arange(m, 0, -1, dtype=float))
    solver = EPO_LP(m, m, weights, lp_scaling=scaled)
    actual = solver.get_alpha(losses, jacobian, relax=relax)
    assert solver.last_move == 'dom'
    expected = np.r_[1., np.zeros(m - 1)]
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)
    assert solver.last_certificate is not None


@pytest.mark.parametrize('m', [2, 3, 5])
@pytest.mark.parametrize('exponent', [-900, 0, 900])
@pytest.mark.parametrize('perturbation', ['ulp_up', 'ulp_down', 'small', 'ordinary'])
def test_near_balance_preserves_small_nonzero_adjustments(m, exponent, perturbation):
    losses, weights = balanced_inputs(m, exponent)
    if perturbation.startswith('ulp'):
        losses[0] = np.nextafter(losses[0], np.inf if perturbation == 'ulp_up' else 0.)
    else:
        losses[0] *= 1. + (1e-10 if perturbation == 'small' else 1e-3)
    expected_gap, expected_a, _ = reference_adjustment(losses, weights)
    _, gap, a = adjustments(losses, weights)
    assert np.any(a != 0.), 'A precision window must never zero a real adjustment'
    # Compare the small vector relative to its own magnitude, not a unit-scale
    # absolute tolerance that would hide the original construction error.
    scale = np.max(np.abs(expected_a))
    np.testing.assert_allclose(a / scale, expected_a / scale, rtol=2e-9, atol=2e-9)
    assert gap >= 0.
    np.testing.assert_allclose(gap, expected_gap, rtol=0., atol=3e-15)


@pytest.mark.parametrize('m', [2, 3, 5])
@pytest.mark.parametrize('up', [False, True])
@pytest.mark.parametrize('scaled', [False, True])
@pytest.mark.parametrize('relax', [False, True])
def test_near_balance_lp_matches_high_precision_or_explicitly_rejects_raw_backend(m, up, scaled, relax):
    losses, weights = balanced_inputs(m)
    losses[0] = np.nextafter(losses[0], np.inf if up else 0.)
    jacobian = np.diag(np.arange(m, 0, -1, dtype=float))
    reference, matrix, bound, objective, branch = reference_lp(losses, weights, jacobian, relax=relax)
    solver = EPO_LP(m, m, weights, lp_scaling=scaled)
    try:
        actual = solver.get_alpha(losses, jacobian, relax=relax)
    except RuntimeError:
        # Raw GLPK can neglect a tiny nonzero constraint. Keep the existing
        # rejection policy; a certified optimum is mandatory in the default path.
        assert not scaled and not relax
        assert solver.failure_count == 1
        assert solver.last_certificate['reason'] == 'inequality constraint violation'
        return
    assert solver.last_move == branch
    assert np.max(matrix @ actual - bound) <= 1e-7
    assert objective @ actual == pytest.approx(reference.fun, abs=1e-7)


@pytest.mark.parametrize('m', [2, 3, 5])
@pytest.mark.parametrize('scaled', [False, True])
@pytest.mark.parametrize('relax', [False, True])
def test_balancing_and_relaxed_lp_keep_original_rules(m, scaled, relax):
    losses = np.linspace(.4, 1.3, m)
    weights = np.linspace(1., 2., m)
    jacobian = np.random.default_rng(91 + m).normal(size=(m, m + 2))
    reference, matrix, bound, objective, branch = reference_lp(losses, weights, jacobian, relax=relax)
    solver = EPO_LP(m, m + 2, weights, lp_scaling=scaled)
    actual = solver.get_alpha(losses, jacobian, relax=relax)
    assert solver.last_move == branch == 'bal'
    assert np.max(matrix @ actual - bound) <= 1e-7
    assert objective @ actual == pytest.approx(reference.fun, abs=1e-7)


@pytest.mark.parametrize('m', [2, 3, 5])
@pytest.mark.parametrize('threshold_factor', [0., .75, 1.25])
def test_small_entropy_selects_the_original_lp_branch_on_both_sides_of_eps(m, threshold_factor):
    # This spread is outside a sqrt(epsilon) window. An inaccurate positive
    # entropy can still select the wrong LP at a caller-supplied small threshold.
    losses, weights = np.ones(m), np.ones(m)
    losses[0] += 3e-8
    exact_gap, _, _ = reference_adjustment(losses, weights)
    eps = threshold_factor * exact_gap
    jacobian = np.diag(np.arange(m, 0, -1, dtype=float))
    reference, matrix, bound, objective, branch = reference_lp(losses, weights, jacobian, eps=eps)
    solver = EPO_LP(m, m, weights, eps=eps)
    actual = solver.get_alpha(losses, jacobian)
    assert solver.last_move == branch
    assert solver.mu_rl == pytest.approx(exact_gap, rel=1e-12, abs=0.)
    assert np.max(matrix @ actual - bound) <= 1e-7
    assert objective @ actual == pytest.approx(reference.fun, abs=1e-7)


@pytest.mark.parametrize('losses,weights', [
    ([1e-300, 1.3e-300], [1e-100, 1e-100]),  # products round to zero
    ([1e-300, 1.3e-300], [1e-20, 1e-20]),    # subnormal products
    ([1e-300, 1e300], [1e300, 1e-300]),      # exact balanced products
    ([1e-8, 1.], [2., 3.]),                # imbalanced, no log clipping
    ([.2, .8], [.8, .2]),                  # normalized importance weights
])
def test_extreme_scales_and_normalized_weights_match_direct_formula(losses, weights):
    losses, weights = np.asarray(losses), np.asarray(weights)
    expected_gap, expected_a, _ = reference_adjustment(losses, weights)
    _, gap, a = adjustments(losses, weights)
    if np.max(np.abs(expected_a)) < 1e-115:
        assert gap == 0.
        np.testing.assert_array_equal(a, np.zeros(2))
    else:
        scale = np.max(np.abs(expected_a))
        np.testing.assert_allclose(a / scale, expected_a / scale, rtol=5e-12, atol=5e-12)
        assert gap == pytest.approx(expected_gap, abs=3e-13)


def test_overflowing_weighted_objectives_are_still_rejected():
    with pytest.raises(ValueError, match='finite; rescale inputs'):
        adjustments([2., 1.], [np.finfo(float).max, 1.])
