"""Numerical contracts observable by a solver caller, including failure paths."""
import json
import pickle
import runpy
import sys
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cvxopt import glpk

from libmoon.solver.gradient.methods import EPOSolveError
from libmoon.solver.gradient.methods.base_solver import AggCore, GradAggSolver
from libmoon.solver.gradient.methods.core.lp_validation import scale_lp, validate_lp_solution
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda_analy
from libmoon.solver.gradient.methods.epo_solver import EPO_LP, mu, _scale_precise_lp
from libmoon.solver.gradient.methods.hv_grad.functions_evaluation import (
    compute_hv_in_higher_dimensions, determine_non_dom_mo_sol, fastNonDominatedSort,
)
from libmoon.solver.gradient.methods import pmgda_solver as pm
from libmoon.solver.mobo.surrogate_models.gaussian_process import GaussianProcess
from libmoon.solver.moea.utils.utils_ea import OperatorDE


@pytest.mark.parametrize("scale", [1e-280, 1.0, 1e300])
def test_epo_gap_is_scale_invariant_including_zero_mass(scale):
    p = np.array([0., .25, .75])
    expected = .25 * np.log(.75) + .75 * np.log(2.25)
    assert mu(p * scale) == pytest.approx(expected)
    assert mu(p, normed=True) == pytest.approx(expected)
    with pytest.raises(ValueError, match="sum to one"):
        mu(p * 2, normed=True)


@pytest.mark.parametrize("args", [([1.], {}), ([1., 1.], {"eps": -1})])
def test_epo_rejects_invalid_configuration(args):
    r, kwargs = args
    with pytest.raises(ValueError):
        EPO_LP(2, 2, r, **kwargs)


@pytest.mark.parametrize("loss, matrix, reason", [
    ([1, 1, 1], np.eye(2), "dimensions"),
    ([1, 1], np.ones((2, 3)), "matching dimensions"),
    ([1, 1], [[1, 0], [2, 1]], "symmetric"),
    ([1, 1], [[1, 3], [3, 1]], "positive semidefinite"),
    ([1, 1], [[1, 0], [0, np.inf]], "finite"),
])
def test_invalid_gram_does_not_enter_backend(loss, matrix, reason):
    lp = EPO_LP(2, 2, np.ones(2))
    with pytest.raises(ValueError, match=reason):
        lp.get_alpha(loss, matrix, C=True)
    assert lp.last_status is None and lp.failure_count == 0


@pytest.mark.parametrize("relaxed", [False, True])
def test_equal_losses_cancelling_inner_products(relaxed):
    # Orthogonal rows with a dot product formed from exactly cancelling terms.
    lp = EPO_LP(2, 2, np.ones(2))
    alpha = lp.get_alpha([1., 1.], np.array([[1., 1.], [-1., 1.]]), relax=relaxed)
    assert lp.last_construction_precision["arithmetic"] == "decimal"
    assert lp.last_move == "dom" and lp.last_status == "optimal"
    assert sum(alpha) == pytest.approx(1)
    assert min(alpha) >= 0
    assert lp.gamma == pytest.approx(2.)
    assert len(lp.last_lp_data["bounds"]) == (4 if relaxed else 5)


def test_decimal_scaling_never_silently_discards_a_nonzero():
    # Both raw values fit in float64, but the quotient does not.
    pair = [Decimal("1e-300"), Decimal("1e100")]
    c, a, b = _scale_precise_lp(pair, [pair], [Decimal(0)], 90)
    np.testing.assert_array_equal(c, [1e-300, 1e100])
    np.testing.assert_array_equal(a, c[None, :])
    assert b[0] == 0
    with pytest.raises(ValueError, match="preserve nonzero"):
        _scale_precise_lp([Decimal("1e-400"), Decimal(1)], [], [], 90)


def test_unknown_backend_status_remains_distinct_from_infeasible(monkeypatch):
    monkeypatch.setattr(glpk, "lp", lambda *a, **kw: ("unknown", None, None, None))
    lp = EPO_LP(2, 2, [1, 1], lp_time_limit_ms=1000)
    with pytest.raises(EPOSolveError, match="GLPK limit") as failed:
        lp.get_alpha([1, 2], np.eye(2))
    exc = pickle.loads(pickle.dumps(failed.value))
    info = json.loads(json.dumps(exc.to_dict(), allow_nan=False))
    assert isinstance(exc, RuntimeError) and info["status"] == "solver_error"
    assert info["move"] == "bal" and info["lp_time_limit_ms"] == 1000
    assert "program" not in info and info["relaxed"] is False
    assert lp.failure_count == 1 and lp.fallback_count == 0


@pytest.mark.parametrize("bad, msg", [
    ({"c": []}, "nonempty"), ({"c": [0, np.inf]}, "finite"),
    ({"a": [[1, 0], [2, 1]]}, "dimensions"), ({"target": [1, 1]}, "dimensions"),
])
def test_scaling_rejects_malformed_data(bad, msg):
    params = dict(c=[1, -1], a=[[1, 0]], b=[1], equality=[[1, 1]], target=[1])
    with pytest.raises(ValueError, match=msg):
        scale_lp(**{**params, **bad})


@pytest.mark.parametrize("x, a, b, reason", [
    ([0., 1.], [[0.]], [0.], "invalid inequality constraint shape"),
    ([0., 1.], [[0., np.nan]], [0.], "nonfinite inequality constraints"),
    ([1e308, 1e308], [[1., 1.]], [0.], "nonfinite inequality residual"),
])
def test_inconsistent_certificate_includes_rejection_reason(x, a, b, reason):
    with pytest.raises(RuntimeError) as e:
        validate_lp_solution(x, 2, a, b, [[1., 1.]], [1.])
    assert e.value.certificate["reason"] == reason


@pytest.mark.parametrize("kwargs", [{"step_size": -1}, {"tol": np.nan}, {"tol": -1}])
def test_invalid_steps_fail_before_evaluation(kwargs):
    with pytest.raises(ValueError):
        GradAggSolver(SimpleNamespace(), torch.ones(1, 2), **kwargs)


@pytest.mark.parametrize("parameters, message", [
    (dict(lbound=0.), "both lower and upper"),
    (dict(lbound=[0., 2.], ubound=1.), "finite ordered"),
    (dict(lbound=0., ubound=np.inf), "finite ordered"),
    (dict(lbound=[0.], ubound=1.), "finite ordered"),
])
def test_invalid_box_preserves_initial_decisions(parameters, message):
    problem = SimpleNamespace(n_var=2, n_obj=2, problem_name="ZDT1", **parameters)
    x = torch.full((1, 2), .5)
    with pytest.raises(ValueError, match=message):
        GradAggSolver(problem, x.clone()).solve(x)
    torch.testing.assert_close(x, torch.full_like(x, .5))


def test_loss_validation_and_ls_preference_precision():
    prefs = np.array([[.1, .9], [.25, .75]])
    core = AggCore(prefs)
    jac = torch.eye(2, dtype=torch.float64)
    np.testing.assert_array_equal(core.get_alpha(jac, None).numpy(), prefs)
    np.testing.assert_array_equal(core.get_alpha(jac, None, 1).numpy(), prefs[1])
    problem = SimpleNamespace(n_var=2, n_obj=2, problem_name="ZDT1",
                              evaluate=lambda x: torch.full_like(x, torch.nan))
    with pytest.raises(ValueError, match="hv_ref"):
        GradAggSolver(problem, prefs, hv_ref=[1.]).solve(jac)
    with pytest.raises(FloatingPointError, match="non-finite objectives"):
        GradAggSolver(problem, prefs, n_epoch=1).solve(jac)


def test_hv_minimization_duplicates_dominated_and_outside():
    values = np.array([[1., 3.], [3., 1.], [1., 3.], [3., 4.], [5., 5.]])
    indices, dominated = determine_non_dom_mo_sol(values.T)
    np.testing.assert_array_equal(indices, [0, 1, 2])
    np.testing.assert_array_equal(dominated, [False, False, False, True, True])
    np.testing.assert_array_equal(fastNonDominatedSort(values.T), [0, 0, 0, 1, 2])
    # Two 3x1 rectangles, minus a 1x1 intersection.
    assert compute_hv_in_higher_dimensions(values.T, [4., 4.]) == pytest.approx(5.)
    assert compute_hv_in_higher_dimensions(values.T - 4., [0., 0.]) == pytest.approx(5.)
    assert compute_hv_in_higher_dimensions(np.empty((2, 0)), [1., 1.]) == 0.


@pytest.mark.parametrize("points, ref", [
    (np.ones((2, 2)), [1]), (np.eye(2), [1, np.inf]),
    ([[1., np.nan], [2., 1.]], [3., 3.]), (np.empty((0, 2)), []),
])
def test_hv_rejects_invalid_geometry(points, ref):
    with pytest.raises(ValueError, match="finite"):
        compute_hv_in_higher_dimensions(points, ref)


@pytest.mark.parametrize("nu", [1, 3, 5, 0])
def test_surrogate_derivatives_and_unsupported_hessian(nu):
    gp = GaussianProcess(2, 1, nu=nu)
    gp.gps[0].optimizer = None
    gp.fit(np.array([[0., 0.], [1., 0.], [1., 1.]]), np.array([[0.], [1.], [.2]]))
    x = np.array([[.45, .15], [.7, .6]])
    result = gp.evaluate(x, cal_std=True, cal_grad=True)
    assert result["hF"] is result["hS"] is None
    for i in range(2):
        h = 1.e-5 * np.eye(2)[i]
        lo, hi = gp.evaluate(x - h), gp.evaluate(x + h)
        for field in ("F", "S"):
            approx = (hi[field] - lo[field]) / 2.e-5
            np.testing.assert_allclose(result["d" + field][..., i], approx, rtol=2e-5, atol=1e-7)
    with pytest.raises(NotImplementedError, match="Hessians"):
        gp.evaluate(x, calc_hessian=True)


def test_operator_de_preserves_batch_and_fixed_bound():
    box = SimpleNamespace(get_lower_bound=np.array([-1., .5, 0.]),
                          get_upper_bound=np.array([1., .5, 2.]))
    parents = np.array([[.5, .5, 1.], [-.5, .5, .2], [.7, .5, 1.5]])
    original = parents.copy()
    with np.errstate(all="raise"):
        child = OperatorDE(parents, parents[::-1], parents, box)
    assert child.shape == parents.shape
    assert np.all(child >= box.get_lower_bound) and np.all(child <= box.get_upper_bound)
    np.testing.assert_array_equal(parents, original)
    np.testing.assert_array_equal(child[:, 1], .5)


@pytest.mark.parametrize("gradients", [
    (torch.tensor([1., 0.]), [1., 0.]),
    (torch.tensor([1, 2]), torch.tensor([3, 4])),
    (np.ones(1), np.ones(2)), (np.array([np.nan]), np.ones(1)),
])
def test_mgda_rejects_invalid_gradients(gradients):
    with pytest.raises(ValueError, match="MGDA"):
        solve_mgda_analy(*gradients)


@pytest.mark.parametrize("factor", [1e-25, 1., 1e25])
def test_mgda_minimum_norm_and_null_space_geometry(factor):
    pair = torch.tensor([[1., 0.], [0., 2.]]) * factor
    torch.testing.assert_close(solve_mgda_analy(*pair), torch.tensor([.8, .2]))
    # Minimize the norm in the plane perpendicular to the final row.
    g = np.array([[1., 0., 1.], [0., 2., -1.], [0., 0., 1.]])
    np.testing.assert_allclose(pm.solve_mgda_null(g), [.8, .4, 0.], atol=2e-6)


def test_pmgda_ray_distance_and_derivative_match_geometry():
    x = torch.tensor([3., 4.])
    ref = torch.tensor([1., 0.])
    distance, derivative = pm.get_nn_pmgda_componets(x, ref)
    assert distance == pytest.approx(4)
    torch.testing.assert_close(derivative, torch.tensor([0., 1.]))
    grad, h = pm.get_Jhf(x, ref, return_h=True)
    assert h == distance
    np.testing.assert_allclose(grad, pm.get_Jhf(x, ref))
    np.testing.assert_allclose(pm.ts_to_np([derivative[None, :]]), [[0., 1.]])
    # d/dx <x,p> - 5*cos(x,p) at [3,4] with p=[1,0].
    np.testing.assert_allclose(pm.get_cosmos_Jhf(x.numpy(), ref.numpy()), [.36, .48], atol=2e-7)
    single = pm.prediction_coefficients(torch.tensor([[3., 0.]]), torch.tensor([1.]))
    torch.testing.assert_close(single, torch.zeros_like(single))


@pytest.mark.parametrize("ray", [[-1., 2.], [0., 0.], [np.inf, 2.], [1.]])
def test_invalid_preference_is_rejected_before_pmgda_normalizes(ray):
    with pytest.raises(ValueError, match="preference"):
        pm.pbi(torch.ones(2), ray)


@pytest.mark.parametrize("kwargs", [
    dict(h_tol=-1), dict(sigma=0.), dict(sigma=1.1), dict(h_val=-1),
    dict(within_band=1), dict(Jacobian_h_losses=[np.nan, .5]),
])
def test_pmgda_rejects_invalid_branch_parameters(kwargs):
    options = dict(Jacobian=torch.eye(2), Jacobian_h_losses=[1., 1.],
                   h_val=1., h_tol=0., sigma=.5)
    with pytest.raises(ValueError):
        pm.solve_pmgda(**{**options, **kwargs})


@pytest.mark.parametrize("slope", [[1.], [1., np.nan]])
def test_pmgda_invalid_derivative(slope):
    with pytest.raises(ValueError):
        pm.prediction_coefficients(torch.eye(2), slope)


def test_pmgda_cannot_certify_overflow_or_wrong_tangent():
    with pytest.raises(RuntimeError, match="overflowed"):
        pm._certify_direction(torch.tensor([np.inf, 1.]), torch.eye(2), np.ones(2))
    with pytest.raises(RuntimeError, match="tangent"):
        pm._certify_direction(torch.ones(2), torch.eye(2), np.ones(2), tangent=np.ones(2))
    with pytest.raises(ValueError, match="directional_backtracking"):
        pm.PMGDASolver(None, None, update_rule="automatic_fallback")


def test_differential_evolution_demo_produces_a_bounded_vector():
    from libmoon.solver.moea.utils import utils_ea

    result = runpy.run_path(utils_ea.__file__, run_name="__main__")["res"]
    assert result.shape == (1, 30)
    assert np.all((result >= 0.) & (result <= 1.))


def test_moead_pfl_demo_reports_the_minimum_pair_distance(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt
    from scipy.spatial.distance import pdist

    from libmoon.solver.moea import moead_pfl
    from libmoon.util import constant

    monkeypatch.setattr(constant, "root_name", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["moead_pfl", "--n-gen", "1", "--problem-name", "RE24"])
    monkeypatch.setattr(plt, "show", lambda: None)
    with plt.rc_context(), torch.random.fork_rng(devices=[]):
        state = np.random.get_state()
        try:
            np.random.seed(42)
            torch.manual_seed(42)
            run = runpy.run_path(moead_pfl.__file__, run_name="__main__")
        finally:
            np.random.set_state(state)
            plt.close()
    expected = pdist(run["alg"].pop.F).min()
    report, = tmp_path.rglob("res.txt")
    assert f"mms: {expected:.4f}" in report.read_text().splitlines()
