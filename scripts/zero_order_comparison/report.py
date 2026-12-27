"""Verify every paid value and regenerate zero-order curves, tables and plots."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from scripts.mobo_comparison.problems import comparison_problem
from scripts.mobo_comparison.protocol import PROBLEMS, SEEDS, SOURCE_REF
from scripts.mobo_comparison.report import area

from .run import (
    BLOCK,
    BUDGET,
    DIRECTIONS,
    FE,
    JOBS,
    METHODS,
    PROTOCOL,
    ROUNDS,
    SIGMA,
    STARTS,
    design,
    physical,
)


def front_indices(y):
    """Indices of distinct nondominated pairs for minimization, ordered by f1."""
    order = np.lexsort((y[:, 1], y[:, 0]))
    second = y[order, 1]
    return order[second < np.minimum.accumulate(np.r_[np.inf, second[:-1]])]


def reports(array):
    """The starting points followed by the eight post-update rows of each round."""
    return np.concatenate((array[:STARTS], array[STARTS + BLOCK - 1 :: BLOCK]))


def validate(name, method, seed, x, y):
    dim = PROBLEMS[name]
    problem = comparison_problem(name, n_var=dim)
    if x.shape != (BUDGET, dim) or y.shape != (BUDGET, 2):
        raise ValueError("Incomplete query history")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite history")
    if np.any(x < problem.lbound) or np.any(x > problem.ubound):
        raise ValueError("Infeasible decision")
    np.testing.assert_allclose(y, problem.evaluate(x), rtol=0, atol=1e-12)
    # Check the values through the other backend. RE21 builds its constants in float32.
    with torch.no_grad():
        replay = problem.evaluate(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(y, replay, rtol=0, atol=1e-7 if name == "RE21" else 1e-12)
    count = BUDGET if method == "Sobol" else STARTS
    expected = physical(problem, design(dim, seed, count))
    np.testing.assert_allclose(x[:count], expected, rtol=0, atol=1e-14)
    if method == "Sobol":
        return

    # Verify ordering, stream pairing, signs and boundary handling for every probe.
    starts = reports(x).reshape(ROUNDS + 1, STARTS, dim)[:-1]
    centers = (starts - problem.lbound) / (problem.ubound - problem.lbound)
    blocks = x[STARTS:].reshape(ROUNDS, STARTS, BLOCK, dim)
    for j in range(STARTS):
        rng = np.random.RandomState(STARTS * seed + j)
        offsets = SIGMA * rng.normal(size=(ROUNDS, DIRECTIONS, dim))
        for side, sign in enumerate((1, -1)):
            expected = physical(problem, centers[:, j, None] + sign * offsets)
            np.testing.assert_allclose(blocks[:, j, side:-1:2], expected, rtol=0, atol=1e-14)


def collect(path):
    curves, terminal, fronts = {}, {}, {}
    with np.load(path, allow_pickle=False) as raw:
        keys = {f"{p}_{m}_{s}_{k}" for p, m, s in JOBS for k in ("x", "y")}
        if set(raw.files) != keys | {"metadata"} or len(raw.files) != len(keys) + 1:
            raise ValueError("Expected one decision and value history per run")
        meta = json.loads(str(raw["metadata"]))
        if meta["protocol"] != PROTOCOL:
            raise ValueError("Incorrect experiment protocol")
        for name, method, seed in JOBS:
            key = f"{name}_{method}_{seed}"
            x, y = raw[key + "_x"], raw[key + "_y"]
            validate(name, method, seed, x, y)
            job = name, method, seed
            curves[job] = np.array([area(y[:n], SOURCE_REF) for n in FE])
            fronts[job] = [(int(i + 1), *y[i]) for i in front_indices(y)]
            if method != "Sobol":
                terminal[job] = reports(y)[-STARTS:]
    return curves, terminal, fronts


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def summarize(curves, terminal, fronts, directory):
    directory.mkdir(parents=True, exist_ok=True)
    fields = ["problem", "method", "seed"]
    write_csv(
        directory / "curves.csv",
        [*fields, "fe", "archive_hv"],
        ((*job, n, hv) for job, curve in curves.items() for n, hv in zip(FE, curve)),
    )
    write_csv(
        directory / "fronts.csv",
        [*fields, "query", "f1", "f2"],
        ((*job, *row) for job, front in fronts.items() for row in front),
    )
    write_csv(
        directory / "returned.csv",
        [*fields, "start", "f1", "f2"],
        ((*job, j, *point) for job, points in terminal.items() for j, point in enumerate(points)),
    )
    last_hv = {job: area(points, SOURCE_REF) for job, points in terminal.items()}
    write_csv(
        directory / "final.csv",
        [*fields, "fe", "archive_hv", "front_size", "returned_hv"],
        ((*job, BUDGET, curves[job][-1], len(fronts[job]), last_hv.get(job)) for job in JOBS),
    )
    summary = {}
    for name in PROBLEMS:
        for method in METHODS:
            matrix = np.array([curves[name, method, s] for s in SEEDS])
            summary[name, method] = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
    for label, values, methods in (
        ("All queries", {job: curve[-1] for job, curve in curves.items()}, METHODS),
        ("Returned points", last_hv, METHODS[:-1]),
    ):
        print(label)
        print("| Problem | " + " | ".join(methods) + " |")
        print("| :-- |" + " --: |" * len(methods))
        for name in PROBLEMS:
            mat = np.array([[values[name, m, s] for s in SEEDS] for m in methods])
            row = []
            for mean, sd in zip(mat.mean(axis=1), mat.std(axis=1, ddof=1)):
                cell = f"{mean:.5f} ± {sd:.5f}"
                row.append(f"**{cell}**" if mean == mat.mean(axis=1).max() else cell)
            print(f"| {name} | " + " | ".join(row) + " |")
    return summary


def main():
    from .plot import render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curves, terminal, fronts = collect(args.archive)
    summary = summarize(curves, terminal, fronts, args.output / "data")
    render(summary, fronts, terminal, args.output / "figures")


if __name__ == "__main__":
    main()
