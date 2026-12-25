"""Preserve represented nonzero LP values and the original feasibility contract."""
import numpy as np
import pytest

from libmoon.solver.gradient.methods.core.lp_validation import scale_lp, validate_lp_solution


@pytest.mark.parametrize('tiny', [np.nextafter(0., 1.), 4e-323, 8e-323])
def test_entire_unsafe_rows_rhs_and_objective_are_preserved(tiny):
    c = np.array([64., tiny])
    a = np.array([[64., tiny], [2., 0.]])
    b = np.array([32., 1.])
    e = np.array([[64., tiny]])
    t = np.array([32.])
    copies = [v.copy() for v in (c, a, b, e, t)]
    cc, aa, bb, ee, tt = scale_lp(c, a, b, e, t)
    np.testing.assert_array_equal(cc, c)
    np.testing.assert_array_equal(aa[0], a[0])
    assert bb[0] == b[0]
    np.testing.assert_array_equal(ee, e)
    np.testing.assert_array_equal(tt, t)
    np.testing.assert_array_equal(aa[1], [1., 0.])
    assert bb[1] == .5
    for original, copy in zip((c, a, b, e, t), copies):
        np.testing.assert_array_equal(original, copy)
    validate_lp_solution(np.array([.5, 0.]), 2, a, b, e, t)
    with pytest.raises(RuntimeError, match='inequality constraint violation'):
        validate_lp_solution(np.array([.6, 0.]), 2, a, b, e, np.array([38.4]))


def test_rhs_underflow_also_preserves_the_whole_row():
    tiny = np.nextafter(0., 1.)
    c = np.ones(2)
    a = np.array([[64., 0.]])
    b = np.array([tiny])
    e, t = a.copy(), b.copy()
    _, aa, bb, ee, tt = scale_lp(c, a, b, e, t)
    for scaled, original in zip((aa, bb, ee, tt), (a, b, e, t)):
        np.testing.assert_array_equal(scaled, original)


@pytest.mark.parametrize('factor', [1., 2., 64.])
@pytest.mark.parametrize('delta,valid', [(5e-8, True), (2e-7, False)])
def test_retained_row_uses_the_same_relative_residual_threshold(factor, delta, valid):
    a = np.array([[64., 4e-323]]) * factor
    b = np.array([32.]) * factor
    certificate_args = (np.array([.5 + delta, 0.]), 2, a, b, np.empty((0, 2)), np.empty(0))
    if valid:
        result = validate_lp_solution(*certificate_args)
        assert result['tolerance'] == 1e-7
        np.testing.assert_allclose(result['inequality_scaled_residual'], delta, atol=1e-15)
    else:
        with pytest.raises(RuntimeError, match='inequality constraint violation') as caught:
            validate_lp_solution(*certificate_args)
        assert caught.value.certificate['tolerance'] == 1e-7


def test_large_dynamic_range_preserves_finite_values():
    c = np.array([1e308, 1e-308])
    a, b = c[None].copy(), np.ones(1)
    e, t = np.ones((1, 2)), np.ones(1)
    cc, aa, bb, _, _ = scale_lp(c, a, b, e, t)
    np.testing.assert_array_equal(cc, c)
    np.testing.assert_array_equal(aa, a)
    np.testing.assert_array_equal(bb, b)
    assert np.isfinite(cc).all() and np.isfinite(aa).all()


def test_empty_constraint_sets_are_supported():
    c, a, b, e, t = scale_lp(np.array([2., 4.]), np.empty((0, 2)), np.empty(0),
                            np.empty((0, 2)), np.empty(0))
    np.testing.assert_array_equal(c, [.5, 1.])
    assert a.shape == e.shape == (0, 2) and b.shape == t.shape == (0,)
