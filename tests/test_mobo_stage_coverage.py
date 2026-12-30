"""Acquisition math and full-budget checks for STAGE-BO and MOCOBO."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from libmoon.solver.mobo import mocobo, stage_bo
from libmoon.solver.mobo.posterior import Posterior
from libmoon.solver.mobo.unified_workflow import resume_mobo, run_mobo
from scripts.mobo_comparison.protocol import PROBLEMS, SEEDS, checkpoints, stem


def test_published_acquisition_traces():
    path = Path(__file__).resolve().parents[1]/"results/mobo/data/coverage-runs.npz"
    with np.load(path, allow_pickle=False) as data:
        for name in PROBLEMS:
            fe = checkpoints(name)
            for seed in SEEDS:
                for method, module in (("STAGE-BO", stage_bo), ("MOCOBO", mocobo)):
                    key = stem(name, method, seed)
                    meta = json.loads(str(data[f"{key}/metadata"]))
                    assert meta["options"] == module.options(None, 2)
                    batches = meta["diagnostics"]
                    assert [b["start"] for b in batches] == fe[:-1]
                    assert len(np.unique(data[f"{key}/x"], axis=0)) == fe[-1]
                    if method == "MOCOBO":
                        loss = data[f"{key}/y"].sum(axis=1)
                        assert meta["cover"]["loss"] == pytest.approx(loss.min())
                        assert meta["cover"]["indices"] == [loss.argmin()]
                        for b in batches:
                            assert b["loss"] == pytest.approx(loss[:b["start"]].min())
                    else:
                        steps = [s for b in batches for s in b["steps"]]
                        assert [s["primary"] for s in steps] == [j % 2 for j in range(fe[-1]-fe[0])]
                        assert np.isfinite([s["thresholds"] for s in steps]).all()


def test_stage_gap_clipping_and_feasibility():
    y = np.array([[0., 100.], [1., 0.]])
    front = np.array([[.99, 31.], [.5, 50.]])
    w, mask, bounds, best = stage_bo._target(front, y, 0)
    np.testing.assert_array_equal(mask, [False, True])
    np.testing.assert_allclose(w, [1., .001])
    assert bounds.item() == 50. and best == 1.
    assert stage_bo._target(np.array([[-2., 3.]]), y, 1)[2].item() == 0.
    # Componentwise clipping alone can still leave no jointly feasible row.
    y3 = np.c_[y, [2., 2.]]
    _, mask, bounds, _ = stage_bo._target(np.zeros((1, 3)), y3, 2)
    assert (y3[:, mask] <= bounds).all(axis=1).any()


def test_stage_constrained_improvement_and_gradient():
    target = stage_bo._target(np.array([[.5, .5]]), np.eye(2), 0)
    w, _, bounds, best = target
    mean, std = np.array([.8, .4]), np.array([.3, .5])
    sigma = np.linalg.norm(std * w)
    z = (best - mean @ w) / sigma
    expected = sigma * (z * norm.cdf(z) + norm.pdf(z)) * norm.cdf((bounds[0]-mean[1])/std[1])
    dm = np.array([[.1, -.2], [.7, .3]])
    ds = np.array([[-.01, .1], [.15, 0.]])
    value, grad = stage_bo._log_cei(mean, std, target, (dm, ds))
    assert np.exp(value) == pytest.approx(expected)

    def score(x):
        return stage_bo._log_cei(mean + dm @ x, std + ds @ x, target)

    delta = 1e-5
    fd = [(score(e) - score(-e))/(2*delta) for e in delta*np.eye(2)]
    np.testing.assert_allclose(grad, fd, rtol=1e-6)
    assert np.isfinite(stage_bo._log_cei(mean + 100, std, target))


def test_stage_path_and_pending_conditioning():
    rng = np.random.default_rng(7)
    x = rng.random((8, 2))
    model = Posterior(x, x**2, 10)
    path = stage_bo._sample_path(model.models[0], 64, rng)
    query = rng.random((3, 2))
    np.testing.assert_allclose(path(query), path(query[::-1])[::-1])
    m, s = model.moments(query)
    stage_bo._believe(model, query[0])
    m2, s2 = model.moments(query)
    np.testing.assert_allclose(m, m2)
    assert (s2[0] < s[0]).all()


def test_coverage_improvement_for_one_and_multiple_centers():
    y = 4. * (1. - np.eye(3))
    samples = np.array([[[0., 0., 3.], [5., 5., 5.]],
                        [[3., 3., 3.], [6., 6., 6.]]])
    indices, loss = mocobo.greedy_cover(y, 2)
    assert len(set(indices)) == 2 and loss == 4.
    np.testing.assert_allclose(mocobo._eci(y, samples, 2, loss), [2., 0.])
    np.testing.assert_allclose(mocobo._eci(y, samples, 1, 8.), [2.5, 0.])
    with pytest.raises(ValueError):
        mocobo.greedy_cover(y, 4)


def test_mocobo_trust_region_credit_and_restart():
    prev = dict(cover=[0, 1], loss=4., start=2, origins=[1, 0],
                regions=[dict(length=.8, successes=0, failures=0),
                         dict(length=.8, successes=9, failures=0)])
    y = np.array([[0., 4., 4.], [4., 0., 4.], [3., 0., 0.], [6., 6., 6.]])
    cover, loss, regions = mocobo._regions(y, 2, prev)
    assert cover == [0, 2] and loss == 0.
    assert regions[0]["failures"] == 1 and regions[1]["length"] == 1.6
    prev["regions"][0].update(length=.5**7, failures=31)
    prev["origins"] = [0]
    _, _, regions = mocobo._regions(y[:3] + 10., 2, prev)
    assert regions[0]["length"] == .8 and regions[1]["successes"] == 9
    center = np.full(40, .5)
    pool = mocobo._pool(center, .8, 20, np.random.default_rng(0))
    assert (pool != center).any(axis=1).all()
    assert (np.abs(pool - center) <= .4).all()


@pytest.mark.parametrize("module, opts", [(stage_bo, {"population": 2}), (stage_bo, {"x": 1}),
                                         (mocobo, {"k": 2}), (mocobo, {"samples": True})])
def test_invalid_options(module, opts):
    with pytest.raises(ValueError):
        module.options(opts, 2)


@pytest.mark.parametrize("method, opts", [
    ("stage_bo", dict(population=10, generations=3, features=48, raw_samples=16, restarts=2)),
    ("mocobo", dict(candidates=24, k=2, samples=3)),
])
def test_real_batch_resume_and_final_partial_batch(tmp_path, method, opts):
    bounds = np.array([[-2., 1.], [1., 4.]])
    design = np.random.default_rng(5).random((6, 2))
    calls = []

    def evaluate(x):
        assert ((bounds[0] <= x) & (x <= bounds[1])).all()
        calls.extend(x.copy())
        return np.column_stack([((x - a)**2).sum(axis=1) for a in [-.5, 1., 2.]])

    contract = dict(identity="quadratic", bounds=bounds, n_obj=3, reference=[32.]*3)
    config = dict(method=method, seed=8, budget=13, batch=3, initial_design=design,
                  solver_options=opts, **contract)
    whole = run_mobo(evaluate, output=tmp_path/"whole", **config)
    assert len(calls) == whole["charged"] == 13 and not whole["duplicate_inputs"]
    with np.load(tmp_path/"whole"/"observations.npz") as archive:
        x, y = archive["x"], archive["y"]
    np.testing.assert_array_equal(x, calls)
    calls.clear()
    part = run_mobo(evaluate, output=tmp_path/"part", stop_after=9,
                    initial_observations=y[:6], initial_source="shared", **config)
    end = resume_mobo(evaluate, part["checkpoint"], output=tmp_path/"end", **contract)
    assert end["charged"] == 13 and end["reused_initial"] == 6
    assert end["primary_hv"] == pytest.approx(whole["primary_hv"])
    np.testing.assert_allclose(calls, x[6:], atol=1e-10)
    stats = json.loads((tmp_path/"end"/"result.json").read_text())
    batches = stats[method + "_batches"]
    assert [b["start"] for b in batches] == [6, 9, 12]
    if method == "stage_bo":
        assert [s["primary"] for b in batches for s in b["steps"]] == [0, 1, 2]*2 + [0]
    else:
        assert end["cover"] == whole["cover"]
        ids = end["cover"]["indices"]
        assert end["cover"]["loss"] == pytest.approx(y[ids].min(axis=0).sum())
        assert len(ids) == 2 and batches[-1]["origins"] == [0]
        with pytest.raises(ValueError, match="k <= batch"):
            run_mobo(evaluate, **dict(config, batch=1), output=tmp_path/"bad")
