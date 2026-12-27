"""Validate the raw Figure 7 runs and regenerate both reference conventions."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from libmoon.solver.mobo.utils.lhs import lhs
from scripts.mobo_comparison.problems import comparison_problem

from .protocol import (
    ALL_METHODS,
    BATCH,
    BUDGET,
    METHODS,
    PAPER_REF,
    PROBLEMS,
    SEEDS,
    SOURCE_REF,
    UPSTREAM,
    checkpoints,
    stem,
)

JOBS = tuple(itertools.product(PROBLEMS, ALL_METHODS, SEEDS))
REFERENCES = {"source": SOURCE_REF, "caption": PAPER_REF}
DISPLAY = {
    METHODS[0]: "DirHV-EGO",
    UPSTREAM: "PSL-DirHV-EI",
    METHODS[2]: "PSL-MOBO",
    METHODS[1]: "PSL-DirHV-EI (Plus)",
}
PANEL = (METHODS[0], UPSTREAM, METHODS[2])


def area(y, reference):
    """2-D minimization HV from a sorted sweep, independent of the solver's pymoo HV."""
    points = np.asarray(y, dtype=float)
    r = np.asarray(reference, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected a finite matrix of objective pairs")
    kept = points[(points < r).all(axis=1)]
    ordered = kept[np.argsort(kept[:, 0])]
    heights = r[1] - np.minimum.accumulate(ordered[:, 1])
    widths = np.diff(np.r_[ordered[:, 0], r[0]])
    return float(heights @ widths)


def initial_design(problem, seed):
    """Replay the LHS without altering the caller's global random stream."""
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        unit = lhs(problem.n_var, samples=checkpoints(problem.problem_name)[0])
    finally:
        np.random.set_state(state)
    return problem.lbound + (problem.ubound - problem.lbound) * unit


def validate(name, method, seed, run):
    meta = json.loads(str(run["metadata"]))
    expected = dict(
        problem=name,
        method=method,
        seed=seed,
        dimension=PROBLEMS[name],
        initial=checkpoints(name)[0],
        batch=BATCH,
        budget=BUDGET,
        reference=list(PAPER_REF),
    )
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError(f"Mismatched run metadata for {name}, {method}, seed {seed}")
    x, y = run["x"], run["y"]
    problem = comparison_problem(name, n_var=PROBLEMS[name])
    if x.shape != (BUDGET, problem.n_var) or y.shape != (BUDGET, 2):
        raise ValueError("Incomplete evaluation history")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite observations")
    if (x < problem.lbound - 1e-12).any() or (x > problem.ubound + 1e-12).any():
        raise ValueError("Decision outside problem bounds")
    np.testing.assert_array_equal(run["fe"], checkpoints(name))
    np.testing.assert_allclose(
        x[: meta["initial"]], initial_design(problem, seed), atol=1e-14, rtol=0
    )
    observed = problem.evaluate(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(y, observed, rtol=2e-12, atol=2e-12)
    curves = {}
    for label, ref in REFERENCES.items():
        values = np.array([area(y[:fe], ref) for fe in checkpoints(name)])
        if (np.diff(values) < -1e-12).any():
            raise ValueError("HV of a growing history decreased")
        curves[label] = values
    np.testing.assert_allclose(curves["caption"], run["hv"], atol=2e-12, rtol=2e-12)
    meta["duplicate_inputs"] = len(x) - len(np.unique(x, axis=0))
    return curves, meta


def collect(folders):
    """Pack exactly one output per job without selecting by measured performance."""
    arrays = {}
    for job in JOBS:
        tag = stem(*job)
        paths = [d / (tag + ".npz") for d in folders if (d / (tag + ".npz")).exists()]
        if len(paths) != 1:
            raise ValueError(f"Expected one run for {tag}, got {len(paths)}")
        with np.load(paths[0], allow_pickle=False) as run:
            for key in ("x", "y", "fe", "hv", "metadata"):
                arrays[f"{tag}/{key}"] = run[key]
    return arrays


def summarize(arrays):
    runs = {}
    start = {}
    diagnostics = []
    for job in JOBS:
        tag = stem(*job)
        data = {k: arrays[f"{tag}/{k}"] for k in ("x", "y", "fe", "hv", "metadata")}
        runs[job], meta = validate(*job, data)
        name, method, seed = job
        bank = data["x"][: meta["initial"]]
        np.testing.assert_array_equal(bank, start.setdefault((name, seed), bank))
        diagnostics.append(
            dict(
                problem=name,
                method=method,
                seed=seed,
                duplicates=meta["duplicate_inputs"],
                convergence_warnings=meta["gp_warnings"],
                lbfgs_warnings=meta["gp_fit_warnings"],
                python=meta["python"],
                **meta["versions"],
            )
        )
    summary = {}
    rows = []
    for name, method, label in itertools.product(PROBLEMS, ALL_METHODS, REFERENCES):
        values = np.stack([runs[name, method, seed][label] for seed in SEEDS])
        avg, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        summary[name, method, label] = (avg, sd)
        for i, fe in enumerate(checkpoints(name)):
            rows.append(
                dict(
                    problem=name,
                    method=method,
                    ref=REFERENCES[label][0],
                    fe=fe,
                    mean=avg[i],
                    sd=sd[i],
                    **{f"seed_{s}": values[s, i] for s in SEEDS},
                )
            )
    return summary, rows, diagnostics


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table(summary, label, methods=PANEL):
    lines = [
        "| Problem | " + " | ".join(DISPLAY[m] for m in methods) + " |",
        "| :-- |" + " --: |" * len(methods),
    ]
    for name in PROBLEMS:
        stats = [
            (avg[-1], sd[-1]) for avg, sd in (summary[name, method, label] for method in methods)
        ]
        best = max(x[0] for x in stats)
        cells = []
        for mean, std in stats:
            cell = f"{mean:.5f} ± {std:.5f}"
            cells.append(f"**{cell}**" if mean == best else cell)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--runs", type=Path, nargs="+", help="One or more raw run directories")
    group.add_argument("--archive", type=Path, help="Replot the released NPZ")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.runs:
        arrays = collect(args.runs)
    else:
        with np.load(args.archive, allow_pickle=False) as a:
            arrays = dict(a)
    summary, rows, diagnostics = summarize(arrays)
    data = args.output / "data"
    data.mkdir(exist_ok=True, parents=True)
    if not args.archive or args.archive.resolve() != (data / "runs.npz").resolve():
        np.savez_compressed(data / "runs.npz", **arrays)
    write_csv(data / "curves.csv", rows)
    write_csv(data / "final.csv", [r for r in rows if r["fe"] == BUDGET])
    write_csv(data / "diagnostics.csv", diagnostics)
    from .plot import render

    for label, ref in REFERENCES.items():
        render(summary, label, ref, PANEL, DISPLAY, args.output / "figures")
        print(label, table(summary, label), sep="\n")
    render(
        summary,
        "caption",
        PAPER_REF,
        (UPSTREAM, METHODS[1]),
        DISPLAY,
        args.output / "figures",
        comparison=True,
    )
    print("Update comparison", table(summary, "caption", (UPSTREAM, METHODS[1])), sep="\n")


if __name__ == "__main__":
    main()
