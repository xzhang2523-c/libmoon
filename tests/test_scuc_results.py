"""Recompute the paired SCUC archives from the stored LibMOON evaluations."""

import json
from pathlib import Path

import numpy as np
import pytest

from libmoon.util import get_problem

ROOT = Path(__file__).resolve().parents[1]


def test_scuc_archives():
    initial = []
    for dim in (3, 36):
        name = f"SCUC-GMLC-{dim}D"
        problem = get_problem(name)
        path = ROOT / "results" / "scuc" / (name + ".json")
        data = json.loads(path.read_text(encoding="utf8"))
        assert data["problem"] == name and data["solver"] == "libmoon.solver.moea.solve_moea"
        assert data["seed"] == 7 and data["method"] == "nsga2"
        rows = data["evaluations"]
        assert len(rows) == 36 and data["population"] == 12
        assert all(r["max_residual"] <= 1e-4 for r in rows)
        prices = np.array([problem.prices(r["x"]) for r in rows])
        assert prices.shape == (36, 36)
        values = np.array([r["objectives"] for r in rows])
        assert np.isfinite(values).all() and (values > 0).all()
        initial.append(np.column_stack((prices[:12], values[:12])))

        # In two dimensions only strict emissions improvements survive the cost scan.
        best = np.inf
        front = []
        hv = 0.0
        cap, ceiling = data["reference"]
        for cost, emissions in sorted(map(tuple, values)):
            if emissions < best:
                front.append([cost, emissions])
                hv += (cap - cost) * (ceiling - emissions)
                best = ceiling = emissions
        np.testing.assert_allclose(sorted(data["front"]), front, rtol=1e-12)
        assert data["hypervolume"] == pytest.approx(hv, rel=1e-11)
    np.testing.assert_allclose(*initial, rtol=1e-10, atol=1e-9)
