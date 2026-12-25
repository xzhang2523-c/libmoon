"""Regenerate the six-seed report on CPU from the final CSV measurements."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from .audit import NAMES, TASKS, grid
from .train import METHODS, RECIPES, SEEDS, hypervolume, schedule

DATA = Path(__file__).resolve().parents[2] / "results/PSL/data"


def records(path, keys):
    rows = {}
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            k = tuple(row[name] for name in keys)
            if k in rows:
                raise ValueError(f"{path.name}: duplicate key {k}")
            rows[k] = row
    return rows


def take(rows, *parts):
    k = tuple(map(str, parts))
    if k not in rows:
        raise ValueError(f"Missing record {k}")
    return rows.pop(k)


def read_grid(rows, t, m, seed, dense):
    group = [take(rows, t, m, seed, i) for i in range(20 if dense else 11)]
    alpha = np.array([[r["alpha1"], r["alpha2"]] for r in group], dtype=float)
    grid(alpha, dense)
    losses = np.array([[r["L1"], r["L2"]] for r in group], dtype=float)
    if not np.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("Expected finite nonnegative losses")
    if not dense and t != "vlmop1":
        acc = np.array([[r["accuracy1"], r["accuracy2"]] for r in group], dtype=float)
        if not np.isfinite(acc).all() or (acc < 0).any() or (acc > 1).any():
            raise ValueError("Invalid test accuracies")
        return alpha, acc
    return alpha, losses


def read_mapping(path):
    """Pair seeds by input weight before computing each sample covariance."""
    rows = records(path, ("task", "method", "seed", "index"))
    blocks = {}
    for t, m in product(TASKS, METHODS):
        series = [read_grid(rows, t, m, s, True) for s in SEEDS]
        w = series[0][0]
        for weights, _ in series[1:]:
            np.testing.assert_array_equal(weights, w)
        y = np.stack([z for _, z in series])
        mean = y.mean(0)
        delta = y - mean
        cov = np.einsum("spi,spj->pij", delta, delta) / (len(SEEDS) - 1)
        blocks[t, m] = w, y, mean, cov, y.std(0, ddof=1)
    if rows:
        raise ValueError("Unexpected mapping records")
    return blocks


def table(data):
    """Compute the union area within each seed before taking the mean."""
    points = records(data / "points.csv", ("task", "method", "seed", "index"))
    seeds = records(data / "by-seed.csv", ("task", "method", "seed"))
    summary = records(data / "summary.csv", ("task", "method"))
    lines = ["| Task | HyperNet | LORPMAN |", "| :-- | --: | --: |"]
    for t, name in zip(TASKS, NAMES):
        scores = []
        for m in METHODS:
            values = []
            for s in SEEDS:
                _, xy = read_grid(points, t, m, s, False)
                hv = hypervolume(xy, minimize=t == "vlmop1")
                row = take(seeds, t, m, s)
                np.testing.assert_allclose(hv, float(row["hv"]), atol=1.0e-10, rtol=0)
                values.append(hv)
            stats = np.mean(values), np.std(values, ddof=1)
            saved = take(summary, t, m)
            if int(saved["n"]) != len(SEEDS):
                raise ValueError("Expected six seeds")
            np.testing.assert_allclose(
                stats, [float(saved["mean_hv"]), float(saved["sd_hv"])], rtol=0, atol=1.0e-10
            )
            scores.append(stats)
        best = max(x for x, _ in scores)
        cells = []
        for avg, sd in scores:
            cell = f"{avg:.5f} ± {sd:.5f}"
            cells.append(f"**{cell}**" if avg == best else cell)
        lines.append("| " + " | ".join([name, *cells]) + " |")
    if points or seeds or summary:
        raise ValueError("Unexpected extra metric records")
    return "\n".join(lines) + "\n"


def image_table(blocks):
    lines = [
        "| Task | Method | Weighted cross-entropy ↓ | Nondominated points ↑ |",
        "| :-- | :-- | --: | --: |",
    ]
    for t, name in zip(TASKS[:2], NAMES[:2]):
        for m, label in zip(METHODS, ("HyperNet", "LORPMAN")):
            weights, y, *_ = blocks[t, m]
            cost = (y * weights).sum(2).mean(1)
            weak = (y[:, None, :, :] <= y[:, :, None, :]).all(-1)
            strict = (y[:, None, :, :] < y[:, :, None, :]).any(-1)
            nd = (~(weak & strict).any(2)).sum(1)
            lines.append(
                f"| {name} | {label} | {cost.mean():.5f} ± {cost.std(ddof=1):.5f} | {nd.mean():.2f} ± {nd.std(ddof=1):.2f} |"
            )
    return "\n".join(lines) + "\n"


def read_training(path):
    traces = {}
    rows = records(path, ("task", "method", "seed", "epoch"))
    for t, m in product(TASKS[:2], METHODS):
        cfg = RECIPES[t, m]
        z = np.empty((len(SEEDS), cfg.epochs))
        for s in SEEDS:
            for i in range(1, cfg.epochs + 1):
                r = take(rows, t, m, s, i)
                rate = cfg.lr * schedule((i * 469 - 1) / (cfg.epochs * 469 - 1), False)
                np.testing.assert_allclose(float(r["lr"]), rate, rtol=1.0e-8, atol=1.0e-12)
                z[s, i - 1] = float(r["weighted_ce"])
        if not np.isfinite(z).all() or (z < 0).any():
            raise ValueError("Invalid training observations")
        traces[t, m] = z
    if rows:
        raise ValueError("Unexpected training observations")
    return traces


def render(data, output):
    from . import mapping
    from .explore import build

    blocks = read_mapping(data / "mapping.csv")
    markdown = table(data) + "\n" + image_table(blocks)
    traces = read_training(data / "training.csv")
    output.mkdir(exist_ok=True, parents=True)
    mapping.overlay(blocks, output, False)
    mapping.overlay(blocks, output)
    mapping.margins(blocks, output)
    mapping.training_curves(traces, output)
    build(blocks, output)
    (output / "table.md").write_text(markdown, encoding="utf8", newline="\n")
    print(markdown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path("build/psl-comparison"))
    args = parser.parse_args()
    render(args.data, args.output)
