"""Validate the paired experiment logs without downloading benchmark data."""

import json
from pathlib import Path

import numpy as np
import pytest

from libmoon.util import get_problem


@pytest.mark.parametrize("name,rounds", [("FMOL-MULTIMNIST", 100), ("FMOL-2MNIST-FMNIST", 3)])
def test_matched_fmol_histories(name, rounds):
    path = Path(__file__).resolve().parents[1] / "results" / "federated"
    p = get_problem(name)
    initial, sizes = None, None
    for method in ("exact", "step", "fedavg"):
        data = json.loads((path / f"{name}-0-{method}.json").read_text(encoding="utf8"))
        assert data["method"] == method and data["problem"] == name
        assert data["seed"] == 0 and data["classes"] == list(p.classes)
        assert data["clients"] == p.clients and data["local_steps"] == p.local_steps
        assert data["rounds"] == rounds and data["test"] == 10000
        assert sum(data["client_sizes"]) == data["train"] == 60000
        assert len(data["client_sizes"]) == p.clients and min(data["client_sizes"]) > 0
        rows = data["history"]
        assert [row["round"] for row in rows] == list(range(rounds + 1))
        for metric in ("loss", "accuracy", "weights"):
            values = np.array([row[metric] for row in rows])
            assert values.shape == (rounds + 1, p.n_obj)
            assert np.isfinite(values).all() and np.min(values) >= 0
            if metric != "loss":
                assert np.max(values) <= 1
            if metric == "weights":
                np.testing.assert_allclose(values.sum(1), 1, atol=1e-10)
        start = [rows[0]["loss"], rows[0]["accuracy"]]
        if initial is None:
            initial, sizes = start, data["client_sizes"]
        np.testing.assert_allclose(start, initial)
        assert data["client_sizes"] == sizes
