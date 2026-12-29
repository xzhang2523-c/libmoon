"""Render paired client radars from the recorded Multi-MNIST comparison."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from libmoon.metrics.radar import _radar_geometry
from libmoon.visulization.federated import COLORS


METHODS = ("MosT", "STCH-Set")
INK, MUTED, GRID = "#112C45", "#426078", "#CBDAE6"


def load_results(directory, seeds=range(5)):
    results = {}
    for seed in seeds:
        for method in METHODS:
            record = json.loads((directory / f"{method}-{seed}.json").read_text(encoding="utf8"))
            if record["method"] != method or record["seed"] != seed:
                raise ValueError("Wrong method or seed")
            if results:
                first = next(iter(results.values()))
                keys = ("problem", "clients", "split_seed", "alpha", "steps", "batch_size",
                        "lr", "models", "held_out")
                if any(record[k] != first[k] for k in keys):
                    raise ValueError("Use matching partitions and budgets")
            raw = np.array(record["accuracy"])
            if (raw.shape != (5, 100, 2) or not np.isfinite(raw).all()
                    or raw.min() < 0 or raw.max() > 1):
                raise ValueError("Expected five models with two task accuracies per client")
            scores = raw.mean(axis=2)
            coverage, outline = _radar_geometry(scores)
            if (abs(coverage - record["coverage"]) > 1e-10
                    or abs(scores.max(0).mean() - record["mean_best"]) > 1e-10):
                raise ValueError("Recorded summaries disagree with client scores")
            results[method, seed] = dict(record, scores=scores, outline=outline)
    return results


def draw_panel(ax, record):
    scores = record["scores"]
    n = scores.shape[1]
    theta = np.arange(n) * (2 * np.pi / n)
    angles = np.r_[theta, 2 * np.pi]
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.155)
    ax.set_axis_off()
    for t in theta:
        ax.plot([t, t], [0, 1], lw=.55, color=GRID, zorder=0)
    for r in [.25, .5, .75, 1.]:
        ax.plot(angles, np.full(n + 1, r), lw=1, color="#ADC2D3", zorder=1)
    for color, row in zip(COLORS, scores):
        values = np.r_[row, row[0]]
        ax.fill(angles, values, color=color, alpha=.085, zorder=2)
        ax.plot(angles, values, color=color, linewidth=1.35, zorder=3)
    x, y = record["outline"].T
    ax.plot(np.arctan2(y, x), np.hypot(x, y), color="#0D1D2B", lw=2.05, zorder=4)
    ax.bar(theta, .021, bottom=1.011, width=2 * np.pi / n, linewidth=0,
           color=[COLORS[i] for i in scores.argmax(axis=0)], zorder=3)
    for j in [0, *range(9, n - 1, 10)]:
        ax.text(theta[j], 1.105, str(j + 1), va="center", ha="center",
                fontsize=9, color=MUTED)
    for r in [.25, .5, .75, 1.]:
        ax.text(np.pi / 5, r, f"{r:.0%}", fontsize=8.8, weight="bold", va="center",
                ha="center", color=INK, zorder=5,
                bbox=dict(facecolor="white", alpha=.88, pad=1, edgecolor="none"))


def comparison_figure(results, seed=0):
    fig = plt.figure(figsize=(13.5, 8.25), facecolor="white")

    def label(x, y, text, size=12, color=INK, bold=False, ha="left"):
        fig.text(x, y, text, fontsize=size, color=color, va="center", ha=ha,
                 weight="bold" if bold else "normal")

    def line(x1, x2, y, color=GRID, width=1):
        fig.add_artist(Line2D([x1, x2], [y, y], transform=fig.transFigure,
                              lw=width, color=color, solid_capstyle="round"))

    label(.036, .949, "MosT vs. STCH-Set", 24, bold=True)
    label(.964, .949, "MULTI-MNIST    /    CLIENT ACCURACY", 11, MUTED, True, "right")
    first = results[METHODS[0], seed]
    label(.037, .893, f"100 client objectives    •    5 models per method    •    "
                      f"{first['steps']} Adam updates    •    Seed {seed}", 13, MUTED)
    line(.037, .963, .856)
    for i, method in enumerate(METHODS):
        x = i * .48
        record = results[method, seed]
        label(.055 + x, .802, method, 18, bold=True)
        label(.343 + x, .799, "Coverage", 11.5, MUTED, ha="right")
        label(.466 + x, .802, f"{record['coverage']:.2%}", 19, bold=True, ha="right")
        ax = fig.add_axes([.067 + x, .141, .386, .632], projection="polar")
        draw_panel(ax, record)
    line(.037, .963, .133)
    for i, color in enumerate((*COLORS, "#0D1D2B")):
        x = .063 + i * .146
        line(x, x + .025, .092, color, 3.7)
        label(x + .035, .092, f"Model {i+1}" if i < 5 else "Union boundary", 11, bold=i == 5)
    label(.5, .039, "Each spoke shows held-out accuracy for one client. The outer ring marks the best model per client.",
          11.8, MUTED, ha="center")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/many-objective/radar"))
    parser.add_argument("--out", type=Path, default=Path("many-objective-radar.png"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    records = load_results(args.directory, [args.seed])
    fig = comparison_figure(records, args.seed)
    fig.savefig(args.out, dpi=180, facecolor="white")
    plt.close(fig)
