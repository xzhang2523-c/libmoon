"""Check the real BoTorch JES acquisition and LibMOON's batch contract."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from botorch.acquisition.multi_objective import utils
from botorch.acquisition.multi_objective.joint_entropy_search import (
    qLowerBoundMultiObjectiveJointEntropySearch,
)
from botorch.utils.multi_objective.pareto import is_non_dominated

from libmoon.metrics import compute_hv
from libmoon.solver.mobo import jes
from libmoon.solver.mobo.unified_workflow import resume_mobo, run_mobo


SMALL = dict(num_pareto_samples=2, num_pareto_points=3, pop_size=32,
             num_restarts=2, raw_samples=8, maxiter=6)
DESIGN = np.random.default_rng(7).random((6, 2))
CONTRACT = dict(identity="jes-test", bounds=[[-2., 1.], [2., 3.]], n_obj=2,
                reference=[45., 45.])


def losses(x):
    return np.stack([((x - center)**2).sum(axis=1) for center in (-1., 1.)], axis=1)


def test_jes_paired_benchmark_batches():
    from scripts.mobo_comparison.protocol import PROBLEMS, SEEDS, checkpoints, stem

    archive = Path(__file__).resolve().parents[1] / "results/mobo/data/jes-runs.npz"
    defaults = jes.options({"estimation_type": "LB2"}, n_obj=2)
    with np.load(archive, allow_pickle=False) as saved:
        for problem in PROBLEMS:
            fe = checkpoints(problem)
            for seed in SEEDS:
                tag = stem(problem, "JES", seed)
                metadata = json.loads(saved[f"{tag}/metadata"].item())
                assert metadata["options"] == defaults
                batches = metadata["diagnostics"]
                assert [b["start"] for b in batches] == fe[:-1]
                np.testing.assert_array_equal([b["batch_size"] for b in batches], np.diff(fe))
                assert all(1 <= b["pareto_points"] <= defaults["num_pareto_points"]
                           and np.isfinite(b["acquisition_value"]) for b in batches)


def test_jes_real_batches_and_resume(tmp_path):
    batches = []

    def callback(x):
        assert ((x >= CONTRACT["bounds"][0]) & (x <= CONTRACT["bounds"][1])).all()
        batches.append(x.copy())
        return losses(x)

    config = dict(**CONTRACT, method="jes", initial_design=DESIGN, seed=7,
                  budget=9, batch=2, solver_options=SMALL)
    rng = torch.get_rng_state()
    full = run_mobo(callback, output=tmp_path/"full", **config)
    assert torch.equal(rng, torch.get_rng_state())
    assert [len(x) for x in batches] == [6, 2, 1]
    assert full["charged"] == full["completed"] == 9
    x = np.concatenate(batches)
    np.testing.assert_allclose(x[:6], DESIGN * [4, 2] + [-2, 1])
    assert full["primary_hv"] == pytest.approx(compute_hv(losses(x), ref_point=CONTRACT["reference"]))
    report = json.loads((tmp_path/"full/result.json").read_text())
    assert [(b["start"], b["batch_size"]) for b in report["jes_batches"]] == [(6, 2), (8, 1)]
    assert all(1 <= b["pareto_points"] <= 3 and np.isfinite(b["acquisition_value"])
               for b in report["jes_batches"])

    batches.clear()
    paused = run_mobo(callback, output=tmp_path/"part", stop_after=8,
                      initial_observations=losses(x[:6]), initial_source="shared", **config)
    state = json.loads(Path(paused["checkpoint"]).read_text())["state"]
    assert {"botorch", "gpytorch", "linear-operator"} <= state["runtime"]["packages"].keys()
    assert "jes.py" in state["runtime"]["implementation"]
    resumed = resume_mobo(callback, paused["checkpoint"], output=tmp_path/"end", **CONTRACT)
    assert [len(b) for b in batches] == [2, 1]
    assert resumed["reused_initial"] == 6 and resumed["charged"] == 9
    np.testing.assert_allclose(np.concatenate(batches), x[6:], atol=1e-8)
    with np.load(tmp_path/"end/observations.npz") as saved:
        np.testing.assert_allclose(saved["y"], losses(x), atol=1e-8)


def test_jes_uses_paired_draws_and_joint_botorch_optimizer(monkeypatch):
    import botorch.optim

    def inspect(**kw):
        acq = kw["acq_function"]
        assert isinstance(acq, qLowerBoundMultiObjectiveJointEntropySearch)
        assert acq.estimation_type == "LB2"
        assert kw["q"] == 2 and not kw["sequential"]
        assert acq.pareto_sets.shape == (2, acq.pareto_fronts.shape[1], 2)
        assert acq.pareto_fronts.shape[-1] == 3
        assert is_non_dominated(acq.pareto_fronts).all()
        expected = utils.compute_sample_box_decomposition(acq.pareto_fronts)
        torch.testing.assert_close(acq.hypercell_bounds, expected)
        targets = -torch.tensor(y)
        expected = (targets - targets.mean(0)) / targets.std(0)
        torch.testing.assert_close(acq.initial_model.train_targets.T, expected)
        with torch.no_grad():
            points = torch.tensor([[.2, .8], [.3, .1]], dtype=torch.double)
            return points, acq(points)

    monkeypatch.setattr(botorch.optim, "optimize_acqf", inspect)
    y = np.column_stack([losses(DESIGN), DESIGN.sum(axis=1)])
    opts = jes.options(dict(SMALL, estimation_type="LB2"), 3)
    points, diag = jes.propose(DESIGN, y, 2, opts)
    np.testing.assert_allclose(points, [[.2, .8], [.3, .1]])
    assert np.isfinite(diag["acquisition_value"])


def test_jes_small_front_reuses_draws_and_propagates_other_failures(monkeypatch):
    draws = []

    def sample(**kw):
        draws.append(torch.rand(2))
        if kw["num_points"] == 3:
            raise RuntimeError("Only found 1 optimal points instead of 3.")
        assert kw["num_points"] == 1
        return "same paths"

    monkeypatch.setattr(utils, "sample_optimal_points", sample)
    assert jes._sample_fronts(None, None, SMALL) == "same paths"
    torch.testing.assert_close(*draws)

    def fail(**kw):
        raise RuntimeError("unrelated numerical failure")

    monkeypatch.setattr(utils, "sample_optimal_points", fail)
    with pytest.raises(RuntimeError, match="unrelated numerical failure"):
        jes._sample_fronts(None, None, SMALL)


@pytest.mark.parametrize("opts", [
    {"num_pareto_samples": 0}, {"num_pareto_points": True}, {"estimation_type": "bad"},
    {"raw_samples": 1}, {"pop_size": 1}, {"unknown": 3}, [],
])
def test_invalid_options_before_any_queries(tmp_path, opts):
    with pytest.raises(ValueError, match="JES"):
        run_mobo(lambda x: pytest.fail("invalid setup spent a query"), **CONTRACT,
                 method="jes", seed=0, budget=8, batch=2, initial_design=DESIGN,
                 output=tmp_path/"bad", solver_options=opts)
    assert not (tmp_path/"bad").exists()
