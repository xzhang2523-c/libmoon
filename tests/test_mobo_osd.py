"""Numerical and budget contracts for MOBO-OSD and its paired HV report."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pymoo.indicators.hv import HV

from libmoon.solver.mobo import osd
from libmoon.solver.mobo.unified_workflow import resume_mobo, run_mobo
from scripts.mobo_comparison.log_gap import SERIES, compare, reference_area
from scripts.mobo_comparison.osd import reference_hv
from scripts.mobo_comparison.problems import comparison_problem
from scripts.mobo_comparison.protocol import BUDGET, PAPER_REF, PROBLEMS, SEEDS
from scripts.mobo_comparison.report import area


def _difference(fun, x, h=1e-5):
    return np.stack([(fun(x + z) - fun(x - z)) / (2 * h) for z in h * np.eye(len(x))], axis=-1)


def test_osd_posterior_and_line_derivatives():
    x = np.random.default_rng(23).random((18, 2))
    q = np.array([.47, .69])
    models = [osd.Matern52(x, f, 40) for f in (np.sin(4*x[:, 0]) + x[:, 1], np.cos(5*x[:, 1]))]
    for gp in models:
        mu, std, grad, dstd = gp.derivatives(q)
        assert gp.predict(q[None, :])[0] == pytest.approx(mu)
        assert std > 0
        np.testing.assert_allclose(
            _difference(lambda z: np.array(gp.derivatives(z)[:2]), q), [grad, dstd],
            rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(_difference(lambda z: gp.derivatives(z)[2], q),
                                   gp.derivatives(q, hessian=True), rtol=1e-5, atol=1e-5)
    anchors, normal = osd._anchors(np.array([[0., 1.], [2., 0.]]))
    np.testing.assert_allclose(normal, [-2 / np.sqrt(5), -1 / np.sqrt(5)])
    np.testing.assert_array_equal(anchors, np.diag([2., 1.]))

    def line(z):
        return osd._line_model(models, z, anchors[0], normal, 1.96)

    loss, gradient, slack, jac, distance = line(q)
    off = osd._posterior(models, q[None, :])[0] - anchors[0] + loss * normal
    assert off @ normal == pytest.approx(0.)
    assert distance == pytest.approx(np.linalg.norm(off))
    np.testing.assert_allclose(slack[2:] - slack[:2], 2 * off)
    np.testing.assert_allclose(_difference(lambda z: line(z)[0], q), gradient, atol=1e-5)
    np.testing.assert_allclose(_difference(lambda z: line(z)[2], q), jac, atol=1e-4)


@pytest.mark.parametrize("m", [2, 3])
def test_osd_exact_hvi(m):
    rng = np.random.default_rng(8)
    reference = np.ones(m)
    hv = HV(ref_point=reference)
    trials = rng.uniform(-.4, 1.35, (32, m))
    for base in (rng.random((18, m)), np.full((2, m), 2.)):
        observed = np.vstack((base, base[:3]))
        expected = [hv(np.vstack((observed, p))) - hv(observed) for p in trials]
        np.testing.assert_allclose(osd._hvi(observed, trials, reference), expected, atol=1e-12)


class _Coordinate:
    def __init__(self, index):
        self.index = index

    def predict(self, x):
        return x[:, self.index]


def test_osd_patch_exclusion_kriging_believer_and_cells():
    models = [_Coordinate(i) for i in range(2)]
    fits = []

    def fit(x, y):
        fits.append(len(y))
        np.testing.assert_array_equal(x, y)
        return models

    x = np.array([[.9, .9]])
    proposals = np.array([[.1, .1], [.05, .3], [.7, .8]])
    groups = np.array([0, 0, 1])
    chosen = osd._select(models, fit, x, x, proposals, groups, np.ones(2), 3,
                         np.random.default_rng(2))
    np.testing.assert_array_equal(chosen, [0, 2, 1])
    assert fits == [2, 3]
    # Observations occupy slots but cannot be returned as new proposals.
    keep = osd._cells(np.array([[.1, .1], [.3, .3], [.2, .2]]), np.array([-1, 1, 2]),
                      np.zeros((1, 2)), -np.ones(2) / np.sqrt(2), 2)
    np.testing.assert_array_equal(keep, [2])
    assert osd._representative(np.array([[1., 1.], [.3, .3], [.4, .5]])) == 1


def test_osd_active_box_and_degenerate_fallback(monkeypatch):
    class Quadratic:
        def __init__(self, center):
            self.center = center

        def derivatives(self, x, hessian=False):
            return 2 * np.eye(2) if hessian else (0., 0., 2 * (x - self.center), np.zeros(2))

    models = [Quadratic(np.array([-1., v])) for v in (0., 1.)]
    point = np.array([0., .5])
    np.testing.assert_allclose(np.abs(osd._tangents(models, point)), [[0.], [1.]], atol=1e-10)
    np.testing.assert_array_equal(osd._patch(models, point, 1, None), point[None, :])
    config = osd.options(dict(n_beta=2, n_cells=2, fit_maxiter=4), 2)
    rng = np.random.default_rng(8)
    x = rng.random((6, 2))
    y = np.ones_like(x)
    monkeypatch.setattr(osd, "_solve", lambda *args: None)
    batch, stats = osd.propose(x, y, np.ones(2), 3, config, 4)
    assert stats["fallback_points"] == 3 and stats["feasible_directions"] == 0
    assert len(np.unique(batch, axis=0)) == 3 and np.all((0 <= batch) & (batch <= 1))


def test_osd_three_objective_batch():
    x = np.random.default_rng(9).random((10, 3))
    y = np.column_stack([((x - v)**2).sum(axis=1) for v in np.eye(3)])
    config = osd.options(dict(n_beta=3, n_cells=3, n_points=6, fit_maxiter=10), 3)
    batch, stats = osd.propose(x, y, np.full(3, 4.), 2, config, 7)
    assert batch.shape == (2, 3) and np.all((0 <= batch) & (batch <= 1))
    assert len(stats["selected_patches"]) == 2


@pytest.mark.parametrize("bad", [{"n_beta": 1}, {"n_points": True}, {"delta": np.nan},
                                 {"delta": 0}, {"oops": 2}, {"fit_maxiter": 2.5}])
def test_osd_invalid_options(bad):
    with pytest.raises(ValueError):
        osd.options(bad, 2)


def test_osd_replay_physical_batch_and_reuse(tmp_path):
    calls = []
    design = np.random.default_rng(12).random((6, 2))
    bounds = np.array([[-3., -2.], [1., 3.]])
    common = dict(identity="osd-quadratic", n_obj=2, reference=[21., 21.], bounds=bounds)

    def objective(x):
        assert np.all((bounds[0] <= x) & (x <= bounds[1]))
        calls.extend(x.copy())
        return np.column_stack([((x - v)**2).sum(axis=1) for v in (0., .5)])

    opts = dict(n_beta=4, n_cells=10, n_points=12, fit_maxiter=20, maxiter=30)
    args = dict(**common, method="mobo_osd", initial_design=design, seed=7, budget=11,
                batch=2, solver_options=opts)
    result = run_mobo(objective, **args, output=tmp_path / "whole")
    assert result["charged"] == len(calls) == 11
    assert result["duplicate_inputs"] == result["failed"] == 0
    np.testing.assert_array_equal(calls[:6], bounds[0] + design * (bounds[1] - bounds[0]))
    with np.load(tmp_path / "whole/observations.npz") as data:
        x, y = data["x"], data["y"]
    calls.clear()
    part = run_mobo(objective, **args, initial_observations=y[:6], initial_source="bank",
                    output=tmp_path / "part", stop_after=8)
    assert part["new_attempted"] == len(calls) == 2
    end = resume_mobo(objective, part["checkpoint"], **common, output=tmp_path / "end")
    assert end["charged"] == 11 and end["reused_initial"] == 6
    np.testing.assert_array_equal(calls, x[6:])
    assert end["primary_hv"] == pytest.approx(area(y, common["reference"]))
    stats = json.loads((tmp_path / "end/result.json").read_text())
    assert [entry["start"] for entry in stats["osd_batches"]] == [6, 8, 10]
    assert any(entry["candidates"] for entry in stats["osd_batches"])
    with pytest.raises(ValueError, match="fixed solver options"):
        run_mobo(objective, **dict(args, method="sobol"), output=tmp_path / "bad")


def test_continuous_front_areas():
    t = np.linspace(0., 1., 30001)
    s = np.sqrt(2.)
    u = np.linspace(1 / s, 3., len(t))
    v = np.minimum(s * u, 3.)
    x = np.column_stack((np.maximum(1., u), np.maximum(s, v), np.full_like(u, s), v))
    fronts = dict(ZDT1=np.column_stack((t, 1 - np.sqrt(t))),
                  VLMOP1=np.column_stack((t*t, (1 - t)**2)),
                  VLMOP2=1 - np.exp(-4 * np.column_stack((t*t, (1 - t)**2))),
                  RE21=comparison_problem("RE21", 4).evaluate(torch.from_numpy(x)).numpy())
    for name in PROBLEMS:
        assert 0 < reference_area(name) - area(fronts[name], PAPER_REF) < 4e-5


def test_replay_paired_hypervolume_gaps():
    root = Path(__file__).resolve().parents[1] / "results" / "mobo"
    with (np.load(root / "data/runs.npz") as previous,
          np.load(root / "data/osd-runs.npz") as added,
          np.load(root / "data/coverage-runs.npz") as coverage,
          np.load(root / "data/jes-runs.npz") as jes):
        rows = compare(previous, added, coverage, jes)
    with (root / "data/log-hv-difference.csv").open(encoding="utf8") as stream:
        table = list(csv.reader(stream))[1:]
    assert len(rows) == len(table)
    assert sum(r[2] == BUDGET for r in rows) == len(PROBLEMS) * len(SERIES)
    for actual, saved in zip(rows, table):
        assert list(actual[:2]) == saved[:2]
        np.testing.assert_allclose(actual[2:], np.array(saved[2:], float), atol=1e-11, rtol=0)
        assert len(actual[6:]) == len(SEEDS)
    with (root / "osd/vlmop2.csv").open(encoding="utf8") as stream:
        panel = np.array(list(csv.reader(stream))[1:], float).reshape(10, 46, 4)
    np.testing.assert_array_equal(panel[:, -1, 0], np.arange(1, 11))
    assert np.all(np.diff(panel[:, :, 1]) == 4) and np.all(panel[:, -1, 1] == 200)
    assert np.all(np.diff(panel[:, :, 2]) >= -1e-12)
    np.testing.assert_allclose(panel[:, :, 2] + panel[:, :, 3], reference_hv())
