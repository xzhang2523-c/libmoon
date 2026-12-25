"""Exercise the real value-only solvers and check the recorded benchmark."""

import csv
from pathlib import Path

import numpy as np
import pytest

from libmoon.metrics import compute_hv
from scripts.mobo_comparison.protocol import PROBLEMS, SEEDS, SOURCE_REF
from scripts.zero_order_comparison.report import collect, front_indices, reports, validate
from scripts.zero_order_comparison.run import (
    BLOCK,
    BUDGET,
    DIRECTIONS,
    FE,
    JOBS,
    METHODS,
    ROUNDS,
    STARTS,
    run_one,
)

DATA = Path(__file__).resolve().parents[1] / "results" / "zero-order" / "data"


def test_front_removes_dominated_rows_and_repeated_pairs():
    y = np.array([[1, 1], [0, 3], [0, 2], [1, 1], [2, 1], [3, 0]])
    np.testing.assert_array_equal(front_indices(y), [2, 0, 5])


def test_budget_and_reporting_rows():
    assert len(JOBS) == 60
    assert FE[0] == STARTS == 8
    assert BUDGET == 5448
    assert np.all(np.diff(FE) == STARTS * (2 * DIRECTIONS + 1))
    calls = reports(np.arange(BUDGET))
    assert len(calls) == STARTS * (1 + ROUNDS)
    np.testing.assert_array_equal(calls[:STARTS], np.arange(STARTS))
    np.testing.assert_array_equal(calls[-STARTS:], BUDGET - 1 - BLOCK * np.arange(7, -1, -1))


@pytest.mark.parametrize("name", PROBLEMS)
def test_paired_starts_probes_and_solver_replay(name):
    state = np.random.get_state()
    runs = [run_one(name, method, 0, rounds=2) for method in METHODS]
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])
    assert np.random.get_state()[2:] == state[2:]
    with np.load(DATA / "runs.npz", allow_pickle=False) as raw:
        for method, (x, y) in zip(METHODS, runs):
            assert len(x) == len(y) == FE[2]
            np.testing.assert_array_equal(x[:STARTS], runs[-1][0][:STARTS])
            for suffix, got in (("x", x), ("y", y)):
                expected = raw[f"{name}_{method}_0_{suffix}"][: FE[2]]
                np.testing.assert_allclose(got, expected, rtol=0, atol=1e-11)
    ls, mgda = (x[STARTS : FE[1]].reshape(STARTS, BLOCK, -1) for x, _ in runs[:2])
    np.testing.assert_array_equal(ls[:, :-1], mgda[:, :-1])
    assert not np.allclose(ls[:, -1], mgda[:, -1])


def test_invalid_archives_are_rejected(tmp_path):
    path = tmp_path / "missing.npz"
    np.savez(path, x=[0])
    with pytest.raises(ValueError, match="one decision"):
        collect(path)
    with np.load(DATA / "runs.npz", allow_pickle=False) as raw:
        x, y = raw["VLMOP2_ES-LS_0_x"], raw["VLMOP2_ES-LS_0_y"]
    job = ("VLMOP2", "ES-LS", 0)
    with pytest.raises(ValueError, match="Incomplete"):
        validate(*job, x[:-1], y[:-1])
    bad = x.copy()
    bad[0, 0] = 9
    with pytest.raises(ValueError, match="Infeasible"):
        validate(*job, bad, y)
    with pytest.raises(AssertionError):
        validate(*job, x, y + 0.01)
    # The values still match the inputs, but the probe signs have been exchanged.
    x[[8, 9]], y[[8, 9]] = x[[9, 8]], y[[9, 8]]
    with pytest.raises(AssertionError):
        validate(*job, x, y)


def test_all_runs_curves_and_final_values():
    curves, terminal, fronts = collect(DATA / "runs.npz")
    assert len(curves) == len(fronts) == len(JOBS)
    assert len(terminal) == len(PROBLEMS) * 2 * len(SEEDS)
    with (DATA / "curves.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(JOBS) * len(FE)
    for curve in curves.values():
        assert (np.diff(curve) >= -1e-12).all()
    for row, (job, i) in zip(rows, ((job, i) for job in JOBS for i in range(len(FE)))):
        assert (row["problem"], row["method"], int(row["seed"])) == job
        assert int(row["fe"]) == FE[i]
        assert float(row["archive_hv"]) == pytest.approx(curves[job][i], abs=1e-11)
    with (DATA / "final.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(JOBS)
    for row, job in zip(rows, JOBS):
        assert (row["problem"], row["method"], int(row["seed"])) == job
        assert int(row["fe"]) == BUDGET
        assert int(row["front_size"]) == len(fronts[job])
        hv = compute_hv(np.array(fronts[job])[:, 1:], ref_point=SOURCE_REF)
        assert curves[job][-1] == pytest.approx(hv, abs=1e-11)
        assert float(row["archive_hv"]) == pytest.approx(hv, abs=1e-11)
        if job[1] == "Sobol":
            assert row["returned_hv"] == ""
        else:
            returned_hv = compute_hv(terminal[job], ref_point=SOURCE_REF)
            assert float(row["returned_hv"]) == pytest.approx(returned_hv, abs=1e-11)
            assert returned_hv <= hv + 1e-12
