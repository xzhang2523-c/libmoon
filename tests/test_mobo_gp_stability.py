"""Regression checks for posterior prediction with repeated GP observations."""
import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from sklearn.exceptions import ConvergenceWarning

from libmoon.solver.mobo.surrogate_models import gaussian_process
from libmoon.solver.mobo.surrogate_models.gaussian_process import GaussianProcess


@pytest.mark.parametrize("nu", [1, 3, 5, -1])
def test_repeated_observations_have_stable_posterior_and_derivatives(nu):
    rng = np.random.RandomState(231)
    unique = rng.uniform(0.0, 1.0, size=(24, 3))
    x = np.vstack([unique, unique[[5, 12]]])
    y = np.column_stack([np.sin(x[:, 0]) + x[:, 1] ** 2, x[:, 0] - x[:, 2]])
    query = rng.uniform(0.1, 0.9, size=(4, 3))
    gp = GaussianProcess(3, 2, nu=nu)
    for model in gp.gps:
        model.optimizer = None
        # The per-observation alpha keeps the duplicates in the fitted GP, so
        # this exercises prediction even when exact grouping is unavailable.
        model.alpha = np.full(len(x), 1e-10)
    gp.fit(x, y)

    actual = gp.evaluate(query, cal_std=True, cal_grad=True)
    no_grad = gp.evaluate(query, cal_std=True, cal_grad=False)
    mean_only = gp.evaluate(query, cal_std=False, cal_grad=True)
    np.testing.assert_allclose(no_grad["S"], actual["S"], rtol=0, atol=1e-14)
    assert mean_only["S"] is None
    assert mean_only["dS"] is None

    eps = 1e-5
    for objective, model in enumerate(gp.gps):
        mean, std = model.predict(query, return_std=True)
        np.testing.assert_allclose(actual["F"][:, objective], mean, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(actual["S"][:, objective], std, rtol=1e-9, atol=1e-10)
        for dimension in range(query.shape[1]):
            delta = np.zeros_like(query)
            delta[:, dimension] = eps
            high_mean, high_std = model.predict(query + delta, return_std=True)
            low_mean, low_std = model.predict(query - delta, return_std=True)
            np.testing.assert_allclose(actual["dF"][:, objective, dimension],
                                       (high_mean - low_mean) / (2 * eps), rtol=2e-3, atol=2e-6)
            np.testing.assert_allclose(actual["dS"][:, objective, dimension],
                                       (high_std - low_std) / (2 * eps), rtol=2e-3, atol=2e-6)


def test_identical_duplicate_grouping_is_equivalent_and_refittable():
    rng = np.random.RandomState(12)
    unique = rng.uniform(size=(18, 3))
    x = np.vstack([unique, unique[[4, 4, 9]]])
    y = np.column_stack((x[:, 0] ** 2 + x[:, 1], np.sin(x[:, 2])))
    query = rng.uniform(size=(7, 3))
    compressed, full = GaussianProcess(3, 2), GaussianProcess(3, 2)
    for model in compressed.gps + full.gps:
        model.optimizer = None
    for model in full.gps:
        model.alpha = np.full(len(x), 1e-10)
    compressed.fit(x, y)
    full.fit(x, y)
    for a, b in zip(compressed.gps, full.gps):
        assert len(a.X_train_) == len(unique)
        assert len(b.X_train_) == len(x)
        np.testing.assert_allclose(a.alpha[[4, 9]], [1e-10 / 3, 1e-10 / 2])
        for actual, expected in zip(a.predict(query, return_std=True), b.predict(query, return_std=True)):
            np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-9)
        # Duplicates change the likelihood only by a kernel-independent
        # constant, so both differences and hyperparameter gradients agree.
        theta = a.kernel_.theta
        other_theta = theta + np.array([0.1, -0.05, 0.09, 0.03, -0.04])
        left, left_grad = a.log_marginal_likelihood(theta, eval_gradient=True)
        right, right_grad = b.log_marginal_likelihood(theta, eval_gradient=True)
        left_other, left_other_grad = a.log_marginal_likelihood(other_theta, eval_gradient=True)
        right_other, right_other_grad = b.log_marginal_likelihood(other_theta, eval_gradient=True)
        np.testing.assert_allclose(left - right, left_other - right_other, rtol=0, atol=1e-5)
        np.testing.assert_allclose(left_grad, right_grad, rtol=0, atol=1e-5)
        np.testing.assert_allclose(left_other_grad, right_other_grad, rtol=0, atol=1e-5)

    # A later fit without duplicates must recover the caller's scalar noise.
    compressed.fit(unique, y[:len(unique)])
    for model in compressed.gps:
        assert np.isscalar(model.alpha)
        assert model.alpha == 1e-10
        assert len(model.X_train_) == len(unique)

    # Contradictory observations must not be treated as exact duplicates.
    conflicting = y.copy()
    conflicting[-1, 0] += 0.1
    compressed.fit(x, conflicting)
    for model in compressed.gps:
        assert np.isscalar(model.alpha)
        assert len(model.X_train_) == len(x)


def test_failed_line_search_scores_the_returned_kernel(monkeypatch):
    def failed_search(objective, initial, **kwargs):
        trial = initial.copy()
        trial[0] += 1.0
        return OptimizeResult(
            x=initial.copy(), fun=objective(trial, eval_gradient=False),
            success=False, status=2, nit=1, message="ABNORMAL_TERMINATION_IN_LNSRCH",
        )

    monkeypatch.setattr(gaussian_process, "minimize", failed_search)
    gp = GaussianProcess(1, 1)
    x = np.array([[0.0], [0.3], [0.7], [1.0]])
    y = np.array([[0.0], [0.5], [0.2], [0.8]])
    with pytest.warns(ConvergenceWarning, match="failed to converge"):
        gp.fit(x, y)
    fitted = gp.gps[0]
    np.testing.assert_array_equal(fitted.kernel_.theta, fitted.kernel.theta)
    assert fitted.log_marginal_likelihood_value_ == fitted.log_marginal_likelihood(fitted.kernel_.theta)


@pytest.mark.parametrize("optimum, recovered", [(2e-4, True), (.2, False)])
def test_adult_line_search_recovery_uses_projected_gradient(monkeypatch, optimum, recovered):
    from libmoon.solver.mobo.surrogate_models import line_search_recovery

    minimize = line_search_recovery.minimize

    def fail_native(objective, initial, **kwargs):
        if 'options' in kwargs:
            return minimize(objective, initial, **kwargs)
        return OptimizeResult(x=initial.copy(), fun=0.0, status=2, success=False,
                              nit=1, message="ABNORMAL_TERMINATION_IN_LNSRCH")

    def likelihood(theta, eval_gradient=True):
        delta = theta - optimum
        value = 1e9 + float(delta @ delta) / 2
        return (value, delta) if eval_gradient else value

    monkeypatch.setattr(line_search_recovery, "minimize", fail_native)
    model, records = line_search_recovery.adult_psldirhvei_gp(1, 1)
    initial = np.zeros(1)
    bounds = np.array([[-1., 1.]])
    if recovered:
        theta, loss = model.gps[0].optimizer(likelihood, initial, bounds)
        assert loss == likelihood(initial, eval_gradient=False)
        assert abs(theta[0] - optimum) <= line_search_recovery.GTOL
        assert records[0]['recovery']['integrated_decrease'] > 0
    else:
        with pytest.warns(ConvergenceWarning, match="failed to converge"):
            theta, loss = model.gps[0].optimizer(likelihood, initial, bounds)
        np.testing.assert_array_equal(theta, initial)
        assert loss == likelihood(theta, eval_gradient=False)
        assert records[0]['recovery'] is None
    assert records[0]['line_search_failed']
