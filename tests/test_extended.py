"""Small, real CPU experiments; no network, GPUs, or mocked optimizers."""
from argparse import Namespace
import os
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(scope='module')
def tabular_data_root():
    configured = os.environ.get('LIBMOON_TEST_TABULAR_DATA_ROOT')
    if configured:
        return Path(configured)
    checkout_data = Path(__file__).resolve().parents[1] / 'libmoon' / 'problem' / 'mtl' / 'mtl_data'
    if not any(checkout_data.glob('*/*.csv')):
        pytest.skip('The tabular integration tests require an external CSV data root')
    return checkout_data


@pytest.mark.integration
@pytest.mark.parametrize("dataset", ["adult", "compas", "credit"])
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_tabular_datasets_and_real_training_step(dataset, split, tabular_data_root):
    from libmoon.problem.mtl.loaders.adult_loader import Adult
    from libmoon.problem.mtl.loaders.compas_loader import Compas
    from libmoon.problem.mtl.loaders.credit_loader import Credit
    from libmoon.model.fair_model import FullyConnected
    from libmoon.problem.mtl.objectives import BinaryCrossEntropyLoss

    data = {"adult": Adult, "compas": Compas, "credit": Credit}[dataset](
        split=split, data_root=tabular_data_root)
    assert len(data) > 100
    batch = next(iter(torch.utils.data.DataLoader(data, batch_size=16)))
    assert torch.isfinite(batch["data"]).all()
    assert set(batch["labels"].tolist()) <= {0, 1}
    model = FullyConnected([batch["data"].shape[1]])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = next(model.parameters()).detach().clone()
    loss = BinaryCrossEntropyLoss()(model(batch["data"])["logits"], labels=batch["labels"])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before, next(model.parameters()))


@pytest.mark.integration
def test_gaussian_process_predictions_and_analytic_gradients():
    from libmoon.solver.mobo.surrogate_models.gaussian_process import GaussianProcess

    x = np.linspace(0.1, 0.9, 8).reshape(-1, 1)
    y = np.c_[x[:, 0] ** 2, (1 - x[:, 0]) ** 2]
    gp = GaussianProcess(1, 2)
    gp.fit(x, y)
    query = np.array([[0.31], [0.61]])
    prediction = gp.evaluate(query, cal_std=True, cal_grad=True)
    assert prediction["F"].shape == (2, 2)
    assert prediction["S"].shape == (2, 2)
    assert np.isfinite(prediction["F"]).all()
    assert (prediction["S"] >= 0).all()
    eps = 1e-5
    numerical = (gp.evaluate(query + eps)["F"] - gp.evaluate(query - eps)["F"]) / (2 * eps)
    np.testing.assert_allclose(prediction["dF"][:, :, 0], numerical, rtol=1e-3, atol=1e-3)


@pytest.mark.integration
@pytest.mark.parametrize("crossover", ["sbx", "de"])
def test_moead_two_generations(crossover):
    from libmoon.solver.moea.moead import MOEAD
    from libmoon.problem.synthetic.zdt import ZDT1

    solver = MOEAD(n_neighbors=4)
    problem = ZDT1(n_var=4)
    solver.setup(problem, Namespace(crossover=crossover), max_gen=2, pop_size=6)
    solver.solve()
    x, y = solver.solution_pop
    assert x.shape == (6, 4) and y.shape == (6, 2)
    assert ((x >= 0) & (x <= 1)).all()
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y, problem.evaluate(x))


@pytest.mark.integration
@pytest.mark.parametrize("method", ["pslmobo", "psldirhvei"])
def test_mobo_one_real_acquisition_batch(method):
    pytest.importorskip('botorch', reason='Requires the optional mobo extra')
    from libmoon.solver.mobo.methods.pslmobo_solver import PSLMOBOSolver
    from libmoon.solver.mobo.methods.psldirhvei_solver import PSLDirHVEISolver
    from libmoon.problem.synthetic.zdt import ZDT1

    torch.set_default_dtype(torch.float64)
    problem = ZDT1(n_var=2)
    x = torch.tensor([[0.1, 0.8], [0.3, 0.5], [0.6, 0.2], [0.9, 0.1]])
    cls = PSLMOBOSolver if method == "pslmobo" else PSLDirHVEISolver
    solver = cls(problem, x, MAX_FE=5, BATCH_SIZE=1)
    solver.n_steps = 2
    solver.n_pref_update = 4
    solver.n_candidate = 8
    result = solver.solve()
    assert result["x"].shape == (5, 2)
    assert np.isfinite(result["y"]).all()
    np.testing.assert_allclose(result["y"], problem.evaluate(result["x"]), rtol=1e-5)


@pytest.mark.integration
def test_umod_preference_adaptation_branch(tmp_path):
    from libmoon.problem.synthetic.vlmop import VLMOP1
    from libmoon.solver.gradient.methods.umod_solver import UMODSolver
    from libmoon.util import get_prefs

    solver = UMODSolver(VLMOP1(), get_prefs(4, clip_eps=0.1), 0.01, 3, 1e-6, str(tmp_path))
    solver.pfl_train_epoch = 1
    solver.pfl_fit_epoch = 2
    solver.pref_adjust_epoch = 2
    result = solver.solve(torch.full((4, 10), 0.6))
    assert hasattr(solver, "pfl_model")
    assert np.isfinite(result["y"]).all()
    assert (tmp_path / "loss_1.pdf").is_file()


@pytest.mark.integration
def test_hypernetwork_target_backward():
    from libmoon.model.hypernet import HyperNet, LeNetTarget

    hyper = HyperNet(kernel_size=[9, 5])
    target = LeNetTarget(kernel_size=[9, 5])
    weights = hyper(torch.tensor([0.4, 0.6]))
    outputs = target(torch.randn(2, 1, 36, 36), weights)
    loss = sum(value.square().mean() for value in outputs)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in hyper.parameters())


@pytest.mark.integration
def test_dirhvego_one_real_acquisition_batch():
    pytest.importorskip('botorch', reason='Requires the optional mobo extra')
    from libmoon.solver.mobo.methods.dirhvego_solver import DirHVEGOSolver
    from libmoon.problem.synthetic.zdt import ZDT1

    torch.set_default_dtype(torch.float64)
    problem = ZDT1(n_var=2)
    x = torch.tensor([[0.1, 0.8], [0.3, 0.5], [0.6, 0.2], [0.9, 0.1]])
    result = DirHVEGOSolver(problem, x, MAX_FE=5, BATCH_SIZE=1).solve()
    assert result["x"].shape == (5, 2)
    assert np.isfinite(result["y"]).all()
    np.testing.assert_allclose(result["y"], problem.evaluate(result["x"]), rtol=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize("method", ["agg", "epo", "mgda", "pmgda", "random", "pmtl", "hv", "moosvgd"])
def test_multitask_solver_on_real_adult_minibatch(method, tabular_data_root):
    from libmoon.solver.gradient.methods.core.core_mtl import GradBaseMTLSolver
    from libmoon.solver.gradient import EPOCore, MGDAUBCore, PMGDACore, PMTLCore, GradHVCore, MOOSVGDCore
    from libmoon.solver.gradient.methods.base_solver import AggCore, RandomCore
    from libmoon.util.mtl import get_mtl_prefs, model_from_dataset, numel

    prefs = get_mtl_prefs("adult", 3)
    n_var = numel(model_from_dataset("adult"))
    cores = {
        "agg": lambda: AggCore(prefs),
        "epo": lambda: EPOCore(n_var, prefs),
        "mgda": MGDAUBCore,
        "pmgda": lambda: PMGDACore(n_var, prefs),
        "random": RandomCore,
        "pmtl": lambda: PMTLCore(2, n_var, 1, prefs),
        "hv": lambda: GradHVCore(2, n_var, "adult"),
        "moosvgd": lambda: MOOSVGDCore(n_var, prefs),
    }
    solver = GradBaseMTLSolver("adult", 16, 0.001, 1, cores[method](), prefs,
                              data_root=tabular_data_root)
    subset = torch.utils.data.Subset(solver.train_loader.dataset, list(range(16)))
    solver.train_loader = torch.utils.data.DataLoader(subset, batch_size=16)
    before = [next(model.parameters()).detach().clone() for model in solver.model_arr]
    result = solver.solve()
    assert result["loss"].shape == (3, 2)
    assert np.isfinite(result["loss"]).all()
    assert any(not torch.equal(old, next(model.parameters())) for old, model in zip(before, solver.model_arr))
