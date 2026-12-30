"""Replay the archived NSGA-III decisions without repeating the MILPs."""

import json
from pathlib import Path

import numpy as np
import pytest

from libmoon.problem.scuc import SCUC_PROBLEMS, UC_PROBLEMS
from libmoon.solver.moea import solve_moea
from libmoon.util import get_problem


ROOT = Path(__file__).resolve().parents[1] / "results" / "scuc" / "nsga3"


@pytest.mark.parametrize("name", [*SCUC_PROBLEMS, *UC_PROBLEMS])
def test_nsga3_archive(name, monkeypatch):
    report = json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))
    assert report["problem"] == name and report["method"] == "nsga3"
    assert report["backend"] == "libmoon" and report["seed"] == 7
    p = get_problem(name)
    assert tuple(report["objectives"]) == p.objective_names
    records = report["evaluations"]
    size = report["population"]
    assert len(records) == 3 * size and report["generations"] == 3
    x = np.array([r["x"] for r in records])
    y = np.array([r["objectives"] for r in records])
    assert x.shape == (len(records), p.n_var) and ((x >= 0) & (x <= 1)).all()
    assert np.isfinite(y).all() and (y >= 0).all()
    assert all(0 <= r["max_residual"] <= 1e-4 and np.isfinite(r["gap"]) for r in records)
    if name == "SCUC-UCJL30":
        assert all(v <= p.controls(z).max() + 1e-4 for z, v in zip(x, y[:, 1]))
    if name == "PGLIB-UC-RTS":
        np.testing.assert_array_equal(y[:, 1], y[:, 1].round())

    best = np.inf
    expected = []
    for a, b in sorted(map(tuple, y)):
        if b < best:
            expected.append((a, b))
            best = b
    np.testing.assert_allclose(sorted(report["front"]), expected, rtol=1e-11)
    offset = 0

    def replay(batch):
        nonlocal offset
        before = offset
        offset += len(batch)
        np.testing.assert_allclose(batch, x[before:offset], atol=1e-10)
        return y[before:offset].copy()

    monkeypatch.setattr(p, "evaluate", replay)
    reproduced = solve_moea(p, "nsga3", backend="libmoon", budget=len(x), population_size=size,
                             initial_design=x[:size], seed=report["seed"], reference=[6e6, 150000])
    assert offset == len(x)
    np.testing.assert_allclose(sorted(reproduced["y"].tolist()), expected, rtol=1e-11)


def test_paired_gmlc_initial_schedules():
    a, b = (json.loads((ROOT / f"SCUC-GMLC-{dim}D.json").read_text(encoding="utf8"))
            for dim in (3, 36))
    n = b["paired_initial"]
    assert n == a["population"] == b["population"]
    source, target = get_problem(a["problem"]), get_problem(b["problem"])
    for left, right in zip(a["evaluations"][:n], b["evaluations"][:n]):
        np.testing.assert_array_equal(source.prices(left["x"]), target.prices(right["x"]))
        for key in ("objectives", "gap", "max_residual", "time_limit"):
            assert left[key] == right[key]
