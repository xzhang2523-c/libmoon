"""Regression checks for the repository's VLMOP2 PSL reproduction."""

import csv
import random

import numpy as np
import pytest
import torch

from libmoon.metrics.metrics import compute_indicators
from libmoon.problem.synthetic.vlmop import VLMOP2
from libmoon.solver.gradient.methods.epo_solver import EPOCore
from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore
from libmoon.util.gradient import get_moo_Jacobian_batch
from scripts.vlmop2_psl import METHODS, SEEDS, N
from scripts.vlmop2_psl.directions import epo, pmgda
from scripts.vlmop2_psl.evaluate import KEYS, evaluate, independent
from scripts.vlmop2_psl.train import train


@pytest.mark.parametrize("method", ["epo", "pmgda"])
def test_batched_directions_match_both_core_branches(method):
    x = torch.linspace(-0.2, 0.2, 60).reshape(6, 10).requires_grad_()
    y = VLMOP2(n_var=10).evaluate(x)
    jac = get_moo_Jacobian_batch(x, y, 2)
    batched = torch.stack(
        [torch.autograd.grad(y[:, k].sum(), x, retain_graph=True)[0] for k in range(2)], dim=1
    )
    torch.testing.assert_close(jac, batched)
    y = y.detach()
    p = y / y.sum(1, keepdim=True) + torch.tensor([0.001, -0.001])
    p[3:] = torch.tensor([[0.91, 0.09], [0.82, 0.18], [0.07, 0.93]])
    if method == "epo":
        core = EPOCore(10, p)
        actual, first = epo(batched, y, p)
    else:
        core = PMGDACore(10, p)
        actual, first = pmgda(batched, y, p, core.h_eps, core.sigma)
    near_ray = [True, True, True, False, False, False]
    # EPO balances far from the ray, PMGDA predicts close to it.
    assert first.tolist() == (near_ray if method == "pmgda" else [not v for v in near_ray])
    expected = torch.stack([core.get_alpha(jac[i], y[i], i) for i in range(6)])
    # Coefficients need not be unique for collinear objective gradients.
    torch.testing.assert_close(
        (actual[:, :, None] * jac).sum(1), (expected[:, :, None] * jac).sum(1), atol=2e-6, rtol=2e-5
    )


def test_invalid_epo_preference_fails():
    with pytest.raises(ValueError, match="positive"):
        epo(torch.eye(2)[None], torch.ones(1, 2), torch.tensor([[1.0, 0.0]]))


def test_metrics_reference_scale_dominance_and_pairing():
    y = np.array([[0.1, 0.7], [0.4, 0.4], [0.9, 0.1], [0.5, 0.5], [0.1, 0.7]])
    p = np.array([[0.1, 0.9], [0.5, 0.5], [0.9, 0.1], [0.3, 0.7], [0.15, 0.85]])
    vals = compute_indicators(y, p, ref_point=[1.0, 1.0])
    other = independent(y, p)
    # arccos loses precision for collinear vectors. The reference uses atan2.
    for k, expected in zip(KEYS, other):
        assert vals[k] == pytest.approx(expected, abs=1.0e-6 if k == "cross_angle" else 1.0e-12)
    assert vals["hv"] == pytest.approx(0.3 * 0.3 + 0.5 * 0.6 + 0.1 * 0.9)
    assert vals["span"] == pytest.approx(0.6)
    assert vals["lmin"] == 0.0
    assert vals["spacing"] == pytest.approx(
        100 * np.std([0.0, np.sqrt(0.02), 0.4 * np.sqrt(2), np.sqrt(0.02), 0.0])
    )
    shifted = np.roll(p, 1, axis=0)
    reordered = compute_indicators(y, shifted, ref_point=[1.0, 1.0])
    assert reordered["cross_angle"] == pytest.approx(independent(y, shifted)[6], abs=1.0e-6)
    assert reordered["cross_angle"] > vals["cross_angle"] + 10
    assert reordered["hv"] == vals["hv"]


@pytest.fixture(scope="module")
def short_experiment(tmp_path_factory):
    # Run every method and seed through the real optimizer, with a tiny step budget.
    dest = tmp_path_factory.mktemp("vlmop2")
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for method in METHODS:
            for seed in SEEDS:
                train(method, seed, dest / "runs", steps=2)
        checks = evaluate(dest, steps=2)
        assert checks["models_reloaded"] == 30 and checks["metric_checks"] == 270
        assert checks["predictions"] == 30 * N
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.set_num_threads(threads)
    return dest


def rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@pytest.mark.integration
def test_all_six_solvers_restore_and_aggregate(short_experiment):
    dest = short_experiment
    table = rows(dest / "Table7.csv")
    raw = rows(dest / "by_seed.csv")
    assert len(rows(dest / "predictions.csv")) == 600
    assert [r["Method"] for r in table] == list(METHODS)
    assert len(raw) == 30 and len(table[0]) == 19
    for row in table:
        seeds = [r for r in raw if r["Method"] == row["Method"]]
        assert [int(s["Seed"]) for s in seeds] == list(SEEDS)
        for metric in list(raw[0])[2:]:
            vals = [float(s[metric]) for s in seeds]
            assert float(row[metric + "_mean"]) == pytest.approx(np.mean(vals))
            assert float(row[metric + "_std"]) == pytest.approx(np.std(vals, ddof=0))


@pytest.mark.integration
def test_reject_incomplete_protocol(short_experiment):
    # A short experimental run must not be reported as the published protocol.
    with pytest.raises(AssertionError, match="COSMOS-0"):
        evaluate(short_experiment)


@pytest.mark.integration
def test_plot_and_table_exports(short_experiment):
    pytest.importorskip("reportlab")
    pdfium = pytest.importorskip("pypdfium2")
    from PIL import Image

    from scripts.vlmop2_psl.render import PaperFigures

    PaperFigures(short_experiment).render()
    for name in ("Figure4", "Table7", "VLMOP2-PSL"):
        with pdfium.PdfDocument(str(short_experiment / (name + ".pdf"))) as doc:
            assert len(doc) == 1
        with Image.open(short_experiment / (name + ".png")) as image:
            assert image.width == 4200
            image.verify()


def test_reference_ray_integral_and_origin_grid_use_distinct_geometries():
    """Two ways to reproduce academic/psl-theory.md, section 6."""
    from math import atan, cos, erf, exp, log, pi, sin, sqrt

    from scipy.integrate import quad
    from scipy.optimize import brentq

    from libmoon.metrics.metrics import compute_hv

    def polar_area(theta):
        a, b = sin(theta), cos(theta)
        t = np.clip(log(a / b) / 4, -1.0, 1.0)
        radius = min(exp(-((t - 1) ** 2)) / a, exp(-((t + 1) ** 2)) / b)
        return 0.5 * radius**2

    # Split where the optimum switches from the curved front to a boundary.
    hv, _ = quad(
        polar_area, 0, pi / 2, points=[atan(exp(-4)), atan(exp(4))], epsabs=1e-12, epsrel=1e-12
    )
    closed = exp(-4) + 2 * exp(-2) * sqrt(pi / 2) * erf(sqrt(2))
    assert hv == pytest.approx(closed, abs=1e-12)
    assert hv == pytest.approx(0.3421155931, abs=1e-10)

    def front(t):
        return -np.expm1(-np.square(np.array([t - 1, t + 1])))

    def point(u):
        t = brentq(lambda x: front(x) @ np.array([1.0 - u, -u]), -1.0, 1.0)
        return front(t)

    exact = np.array([point(u) for u in np.linspace(0.01, 0.99, 20)])
    grid_hv = compute_hv(exact, ref_point=[1.0, 1.0])
    assert grid_hv == pytest.approx(0.31909, abs=5e-6)
    assert grid_hv < hv
