import numpy as np
import pytest
import torch

from libmoon.util import get_problem, get_uniform_pref, synthetic_init


@pytest.mark.parametrize("method", ["agg", "mgda", "epo", "pmgda", "random", "hv", "svgd", "pmtl"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable in this PyTorch environment"))])
def test_discrete_solver_returns_matching_feasible_objectives(method, device):
    from libmoon.solver.gradient.methods import EPOSolver, MGDAUBSolver, RandomSolver
    from libmoon.solver.gradient.methods.base_solver import GradAggSolver
    from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver
    from libmoon.solver.gradient.methods.gradhv_solver import GradHVSolver
    from libmoon.solver.gradient.methods.moosvgd_solver import MOOSVGDSolver
    from libmoon.solver.gradient.methods.pmtl_solver import PMTLSolver
    problem = get_problem("ZDT1", n_var=4)
    prefs = get_uniform_pref(3, clip_eps=0.1).to(device)
    cls = {"agg": GradAggSolver, "mgda": MGDAUBSolver, "epo": EPOSolver, "pmgda": PMGDASolver,
           "random": RandomSolver, "hv": GradHVSolver, "svgd": MOOSVGDSolver, "pmtl": PMTLSolver}[method]
    kwargs = {"folder_name": None} if method == "pmtl" else {}
    solver = cls(problem=problem, prefs=prefs, step_size=0.1, n_epoch=4, tol=None, **kwargs)
    x = torch.full((3, 4), 0.05, device=device)
    original = x.clone()
    result = solver.solve(x)
    assert np.isfinite(result["y"]).all()
    assert (result["x"] >= problem.lbound).all()
    assert (result["x"] <= problem.ubound).all()
    # The saved state must reproduce the objectives exactly on its own device.
    same_device = problem.evaluate(torch.as_tensor(result["x"], device=device)).detach().cpu().numpy()
    np.testing.assert_array_equal(result["y"], same_device)
    # CPU/CUDA float32 evaluation may differ by a few ULPs.
    np.testing.assert_allclose(result["y"], problem.evaluate(torch.tensor(result["x"])).numpy(),
                               rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(x, original)
    assert len(result["y_history"]) == 4


def test_aggregation_does_not_compute_full_jacobian(monkeypatch):
    from libmoon.solver.gradient.methods import base_solver
    def unexpected(*args, **kwargs):
        raise AssertionError("Scalarization needs only one weighted backward pass")
    monkeypatch.setattr(base_solver, "get_moo_Jacobian_batch", unexpected)
    problem = get_problem("ZDT1", n_var=4)
    prefs = get_uniform_pref(3, clip_eps=0.1)
    solver = base_solver.GradAggSolver(problem, prefs, n_epoch=2)
    solver.solve(synthetic_init(problem, prefs))


@pytest.mark.parametrize("method", ["agg_ls", "agg_tche", "epo", "pmgda"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable in this PyTorch environment"))])
def test_psl_training(method, device):
    from libmoon.solver.psl.core_psl import BasePSLSolver
    torch.manual_seed(42)
    problem = get_problem("ZDT1", n_var=4)
    solver = BasePSLSolver(problem, device=device, epoch=2, batch_size=3, solver_name=method)
    model, history = solver.solve()
    assert len(history) == 2
    assert np.isfinite(history).all()
    with torch.no_grad():
        assert torch.isfinite(problem.evaluate(model(get_uniform_pref(3, clip_eps=0.1).to(device)))).all()


def test_psl_default_device_works_without_cuda(monkeypatch):
    from libmoon.solver.psl.core_psl import BasePSLSolver
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    solver = BasePSLSolver(get_problem("ZDT1"), epoch=1)
    assert next(solver.model.parameters()).device.type == "cpu"


def test_psl_rejects_unimplemented_evolution_strategy():
    from libmoon.solver.psl.core_psl import BasePSLSolver
    with pytest.raises(NotImplementedError, match="use_es"):
        BasePSLSolver(get_problem("ZDT1"), use_es=True)


def test_three_objective_mgda_solver():
    from libmoon.solver.gradient.methods import MGDAUBSolver
    problem = get_problem("DTLZ2", n_var=7)
    prefs = torch.tensor([[0.2, 0.3, 0.5], [0.5, 0.2, 0.3]])
    result = MGDAUBSolver(problem, prefs, n_epoch=2).solve(torch.full((2, 7), 0.4, dtype=torch.float64))
    assert np.isfinite(result["y"]).all()
    np.testing.assert_allclose(result["y"], problem.evaluate(torch.tensor(result["x"])).numpy())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable in this PyTorch environment (check Torch build and driver)")
def test_cuda_aggregation_solver():
    from libmoon.solver.gradient.methods.base_solver import GradAggSolver
    problem = get_problem("ZDT1", n_var=4)
    prefs = get_uniform_pref(3, clip_eps=0.1).cuda()
    result = GradAggSolver(problem, prefs, n_epoch=2).solve(synthetic_init(problem, prefs))
    assert np.isfinite(result["y"]).all()


def test_hypernetwork_import_and_parameter_count():
    from libmoon.model.hypernet import HyperNet
    from libmoon.util.network import numel
    model = HyperNet(kernel_size=[9, 5])
    weights = model(torch.tensor([0.3, 0.7]))
    assert numel(model) > 0
    assert numel(weights) == sum(value.numel() for value in weights.values())
