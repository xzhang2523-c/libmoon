"""Regression for the Adam learning rate also acting as the step tolerance."""
import pytest
import torch

from libmoon.solver.gradient.methods import EPOSolver, MGDAUBSolver, RandomSolver
from libmoon.solver.gradient.methods.base_solver import GradAggSolver
from libmoon.solver.gradient.methods.moosvgd_solver import MOOSVGDSolver
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver
from libmoon.util import get_problem


@pytest.mark.parametrize("solver_cls", [GradAggSolver, MGDAUBSolver, RandomSolver,
                                       EPOSolver, PMGDASolver, MOOSVGDSolver])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_default_uses_requested_budget(solver_cls, dtype, device):
    problem = get_problem("VLMOP2", n_var=2)
    x = torch.tensor([[.35, -.2], [-.15, .35]], device=device, dtype=dtype)
    prefs = torch.tensor([[.4, .6], [.6, .4]], device=device, dtype=dtype)
    solver = solver_cls(problem=problem, prefs=prefs, n_epoch=4)
    assert solver.tol is None
    with torch.random.fork_rng(devices=[] if device == "cpu" else None):
        torch.random.default_generator.manual_seed(7)
        if device == "cuda":
            torch.cuda.manual_seed_all(7)
        result = solver.solve(x)
    assert result["n_iter"] == 4
    assert result["stop_reason"] == "max_epochs"
    assert torch.isfinite(torch.as_tensor(result["y"])).all()


@pytest.mark.parametrize("tol, expected", [(None, 4), (0.0, 4), (0.001, 1)])
def test_explicit_tolerance_is_unchanged(tol, expected):
    problem = get_problem("VLMOP2", n_var=2)
    x = torch.tensor([[.35, -.2]], dtype=torch.float64)
    solver = GradAggSolver(problem, torch.tensor([[.4, .6]]), n_epoch=4, tol=tol)
    result = solver.solve(x)
    assert result["n_iter"] == expected
    assert result["stop_reason"] == ("max_epochs" if expected == 4 else "step_tolerance")
