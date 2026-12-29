"""Plot the two LibMOON archives written by examples/scuc.py."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def load_runs(directory):
    runs = [json.loads((directory / f"SCUC-GMLC-{d}D.json").read_text()) for d in (3, 36)]
    a, b = runs
    if any(
        a[k] != b[k] for k in ("solver", "method", "population", "seed", "reference", "versions")
    ):
        raise ValueError("Use paired runs with the same solver configuration")
    if len(a["evaluations"]) != len(b["evaluations"]):
        raise ValueError("Unmatched evaluation budgets")
    return runs


def plot(runs, output):
    fronts = [np.array(sorted(run["front"])) / [1e6, 1e3] for run in runs]
    labels = ["3D  ·  12-hour blocks", "36D  ·  Hourly"]
    colors = ["#145BB5", "#CF4B16"]
    ink, muted = "#132D46", "#465D72"
    fig = plt.figure(figsize=(11, 7), facecolor="white")
    fig.text(0.065, 0.938, "SCUC Pareto fronts", fontsize=22, color=ink, weight="bold")
    n = len(runs[0]["evaluations"])
    fig.text(
        0.065,
        0.888,
        f"LibMOON   /   NSGA-II      •      RTS-GMLC, 73 buses, 36 hours      •      {n} evaluations per policy class",
        fontsize=12,
        color=muted,
    )
    fig.text(0.067, 0.796, "CO₂ emissions (kt)", color=ink, weight="bold", fontsize=12)
    ax = fig.add_axes([0.092, 0.344, 0.866, 0.417])
    diff = fig.add_axes([0.092, 0.125, 0.866, 0.129], sharex=ax)
    x_min = np.floor(min(f[0, 0] for f in fronts) * 10) / 10
    x_max = np.ceil(max(f[-1, 0] for f in fronts) * 10) / 10
    for panel in (ax, diff):
        panel.set_xlim(x_min - 0.008, x_max + 0.008)
        panel.spines[:].set_visible(False)
        panel.set_axisbelow(True)
        panel.tick_params(axis="both", colors=muted, labelsize=11, length=0, pad=7)
        panel.grid(color="#DEE7EF", linewidth=0.85)
    ax.tick_params(labelbottom=False)
    ax.margins(y=0.07)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    handles = []
    for i, (front, color) in enumerate(zip(fronts, colors)):
        x, y = front.T
        ax.step(
            np.r_[x, x_max],
            np.r_[y, y[-1]],
            where="post",
            color=color,
            linewidth=3 if i == 0 else 1.7,
            linestyle="-" if i == 0 else (0, (4, 2)),
        )
        style = dict(
            marker="o" if not i else "D",
            ms=9 if not i else 6,
            markeredgewidth=1.9 if not i else 0.65,
            markerfacecolor="white" if not i else color,
            markeredgecolor=color if not i else "white",
            color=color,
        )
        ax.plot(x, y, lw=0, zorder=4 + i, **style)
        handles.append(Line2D([], [], lw=2, label=labels[i], **style))
    fig.legend(
        handles=handles,
        frameon=False,
        fontsize=12,
        ncol=2,
        loc="center right",
        bbox_to_anchor=(0.97, 0.809),
        labelcolor=ink,
        columnspacing=1.8,
    )
    fig.text(
        0.067, 0.282, "Lower emissions at the same budget", fontsize=12, weight="bold", color=ink
    )
    fig.text(0.957, 0.282, "36D minus 3D (kt)", fontsize=11, color=muted, ha="right")
    grid = np.unique(np.r_[fronts[0][:, 0], fronts[1][:, 0], x_max])
    grid = grid[grid >= max(front[0, 0] for front in fronts)]
    a, b = [f[np.searchsorted(f[:, 0], grid, side="right") - 1, 1] for f in fronts]
    delta = b - a
    diff.fill_between(grid, 0, np.maximum(delta, 0), step="post", color=colors[0], lw=0)
    diff.fill_between(grid, 0, np.minimum(delta, 0), step="post", color=colors[1], lw=0)
    diff.axhline(0, color=muted, lw=0.8)
    bound = max(1, np.ceil(np.abs(delta).max()))
    diff.set_ylim(-bound * 1.08, bound * 1.08)
    diff.set_yticks([-bound, 0, bound])
    diff.set_xticks(np.arange(x_min, x_max + 0.01, 0.1))
    diff.set_xlabel(
        "36-hour operating cost limit (million USD)", fontsize=12, color=ink, labelpad=9
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=Path("scuc-run"))
    parser.add_argument("--out", type=Path, default=Path("scuc-front.png"))
    args = parser.parse_args()
    plot(load_runs(args.directory), args.out)
