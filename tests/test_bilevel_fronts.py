"""Consistency checks for the two Appendix G front comparisons."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import bilevel_fronts as exp


RESULTS = Path(__file__).resolve().parents[1] / "results" / "bilevel"


@pytest.mark.parametrize("problem", ["circle", "quartic"])
def test_reference_on_lower_optimum(problem):
    lower, upper = exp.PROBLEMS[problem]
    angle = np.arctan(0.5)
    xs = np.linspace(angle, -angle, 17) if problem == "circle" else np.linspace(1., 2., 17)
    front = exp.reference(problem, len(xs))
    np.testing.assert_allclose(exp.objectives_at_response(problem, xs), front, atol=1e-14)
    for x, expected in zip(xs, front):
        point = torch.tensor([x], dtype=torch.float64)
        y = torch.tensor([x] if problem == "circle" else [x, x, 0.],
                         dtype=torch.float64, requires_grad=True)
        grad, = torch.autograd.grad(lower(point, y), y)
        torch.testing.assert_close(grad, torch.zeros_like(y))
        np.testing.assert_allclose(upper(point, y).detach().numpy(), expected, atol=1e-14)
    assert np.all(np.diff(front[:, 0]) > 0)
    assert np.all(np.diff(front[:, 1]) < 0)


@pytest.mark.parametrize("problem", exp.COUNTS)
@pytest.mark.parametrize("method", exp.METHODS)
def test_solve_with_paired_start(monkeypatch, problem, method):
    monkeypatch.setitem(exp.CONFIG[problem][method], "n_epoch", 2)
    row = exp.run_one((problem, 0, 1, method))
    xs, ys, prefs = exp.starts(problem, 0)
    np.testing.assert_array_equal(row["x0"], xs[1].numpy())
    np.testing.assert_array_equal(row["y0"], ys[1].numpy())
    assert np.isfinite([*row["objectives"], row["residual"]]).all()
    if method in {"WC-MHGD", "WC-penalty"}:
        np.testing.assert_allclose(row["prefs"], prefs[1].numpy())
    else:
        assert "prefs" not in row


def test_igd_is_reference_to_set_and_retains_duplicates():
    front = np.array([[0., 1.], [0.5, 0.5], [1., 0.]])
    assert exp.igd(front[[0, 0, 2]], front) == pytest.approx(np.sqrt(0.5) / 3)
    assert exp.igd(front, front) == 0.


def test_all_saved_runs_and_summary():
    payload = json.loads((RESULTS / "runs.json").read_text(encoding="utf8"))
    saved = json.loads((RESULTS / "summary.json").read_text(encoding="utf8"))
    assert len(payload["runs"]) == 6 * 4 * (11 + 26)
    groups = exp.group_runs(payload)
    assert len(groups) == 6 * 4 * 2
    for (problem, method, seed), rows in groups.items():
        assert len(rows) == exp.COUNTS[problem]
        points = exp.coordinates(rows)
        score = saved[problem][method]["per_seed"][seed]
        assert score["seed"] == seed
        assert exp.igd(points, exp.reference(problem)) == pytest.approx(score["igd"], abs=1e-12)
    for problem, methods in exp.summarize(groups).items():
        for method, stats in methods.items():
            expected = saved[problem][method]
            for key in ("igd", "igd_response", "mean_residual"):
                assert stats[key] == pytest.approx(expected[key], abs=1e-12)
            assert stats["max_residual"] == pytest.approx(expected["max_residual"], abs=1e-12)
            for actual, recorded in zip(stats["per_seed"], expected["per_seed"], strict=True):
                assert actual == pytest.approx(recorded, abs=1e-12)


def test_detect_incomplete_and_duplicate_solves():
    payload = json.loads((RESULTS / "runs.json").read_text(encoding="utf8"))
    payload["runs"] = payload["runs"][:1]
    with pytest.raises(ValueError, match="Missing"):
        exp.group_runs(payload)
    payload["runs"] *= 2
    with pytest.raises(ValueError, match="Duplicate"):
        exp.group_runs(payload)
