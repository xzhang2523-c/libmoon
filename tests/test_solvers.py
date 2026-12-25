import numpy as np
import pytest
import torch

from libmoon.problem.synthetic.vlmop import VLMOP1
from libmoon.problem.synthetic.zdt import ZDT1
from libmoon.solver.gradient.methods.base_solver import GradAggSolver
from libmoon.solver.gradient.methods.epo_solver import EPOSolver, EPO_LP, adjustments, mu
from libmoon.solver.gradient.methods.gradhv_solver import GradHVSolver
from libmoon.solver.gradient.methods.mgda_solver import MGDAUBSolver
from libmoon.solver.gradient.methods.moosvgd_solver import MOOSVGDSolver
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver
from libmoon.solver.gradient.methods.pmtl_solver import PMTLSolver
from libmoon.solver.gradient.methods.random_solver import RandomSolver
from libmoon.solver.gradient.methods.umod_solver import UMODSolver
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.util.prefs import get_prefs

SOLVERS = [EPOSolver, MGDAUBSolver, PMGDASolver, PMTLSolver, MOOSVGDSolver, GradHVSolver, RandomSolver, UMODSolver]


@pytest.mark.integration
@pytest.mark.parametrize("cls", SOLVERS)
def test_solver_returns_actual_final_solution(cls, tmp_path):
    problem = VLMOP1(n_var=10)
    prefs = get_prefs(4, clip_eps=0.1)
    x = torch.linspace(-0.7, 0.7, 40).reshape(4, 10)
    original = x.clone()
    solver = cls(problem=problem, prefs=prefs, n_epoch=4, step_size=0.03, tol=1e-6, folder_name=str(tmp_path))
    result = solver.solve(x_init=x)
    assert result["x"].shape == (4, 10)
    assert result["y"].shape == (4, 2)
    assert len(result["hv_history"]) == 4
    assert np.isfinite(result["y"]).all()
    assert np.isfinite(result["hv_history"]).all()
    assert not np.allclose(result["x"], original)
    np.testing.assert_allclose(result["y"], problem.evaluate(result["x"]), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x, original)


@pytest.mark.integration
@pytest.mark.parametrize("agg", ["ls", "tche", "mtche", "pbi", "cosmos", "stche", "smtche"])
def test_aggregation_training_updates_solution(agg):
    problem = VLMOP1()
    prefs = get_prefs(4, clip_eps=0.1)
    x = torch.full((4, 10), 0.75)
    result = GradAggSolver(problem, prefs, n_epoch=5, step_size=0.03, agg_name=agg).solve(x)
    assert not np.allclose(result["x"], x)
    assert np.isfinite(result["y"]).all()
    np.testing.assert_allclose(result["y"], problem.evaluate(result["x"]), rtol=1e-5, atol=1e-6)


@pytest.mark.integration
def test_optimizer_projects_updated_variables_into_bounds():
    problem = ZDT1(n_var=3)
    x = torch.full((3, 3), 0.01)
    original = x.clone()
    result = GradAggSolver(problem, get_prefs(3, clip_eps=0.1), n_epoch=5, step_size=0.5).solve(x)
    assert np.isfinite(result["y"]).all()
    assert (result["x"] >= 0).all() and (result["x"] <= 1).all()
    torch.testing.assert_close(x, original)


def test_zero_epoch_returns_consistent_initial_solution():
    problem = VLMOP1()
    x = torch.zeros(3, 10)
    result = GradAggSolver(problem, get_prefs(3), n_epoch=0).solve(x)
    np.testing.assert_allclose(result["x"], x)
    np.testing.assert_allclose(result["y"], problem.evaluate(x))
    assert result["hv_history"] == []


@pytest.mark.parametrize("m", [2, 3])
def test_mgda_orthogonal_gradients(m):
    alpha = solve_mgda(torch.eye(m))
    np.testing.assert_allclose(alpha, np.ones(m) / m, atol=1e-5)


def test_epo_lp_real_solution_and_zero_losses():
    solver = EPO_LP(2, 2, np.ones(2))
    alpha = solver.get_alpha(np.ones(2), np.eye(2))
    assert solver.last_move == "dom"
    assert solver.last_status == "optimal"
    assert solver.last_certificate["inequality_scaled_residual"] <= 1e-7
    assert np.min(alpha) >= -1e-8
    assert sum(alpha) == pytest.approx(1)
    with pytest.raises(ValueError, match='positive mass'):
        mu(np.zeros(2))
    with pytest.raises(ValueError, match='strictly positive'):
        adjustments(np.zeros(2))
