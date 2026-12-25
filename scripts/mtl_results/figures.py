"""Plot raw test loss pairs in the layout of LibMOON Figure 5."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

from . import IMAGES
from .loss_protocol import FRONTS, SOLVERS, TASKS, read_front


def panels(record):
    rays = np.asarray(record["rays"])
    unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.1))
    fig.subplots_adjust(left=.046, right=.991, bottom=.166, top=.977, hspace=.62, wspace=.28)
    for i, (ax, (key, label)) in enumerate(zip(axes.flat, SOLVERS.items(), strict=True)):
        points = np.asarray(record["losses"][key])
        radius = np.linalg.norm(points, axis=1).max() if record["task"] in IMAGES else points.max()
        ends = unit * radius
        for a, b in ends:
            ax.plot([0, a], [0, b], color=".50", linestyle="--", linewidth=1.15)
        ax.scatter(*points.T, s=18, color="#1f77b4", linewidths=0, zorder=3)
        x, y = np.maximum(ends.max(axis=0), points.max(axis=0))
        # Limit empty space above extreme points. Only the guides may be clipped.
        if 0 < 12 * points[:, 1].max() < y:
            y = 4 * points[:, 1].max()
        ax.set_xlim(-.05 * x, 1.055 * x)
        ax.set_ylim(-.05 * y, 1.055 * y)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(labelsize=9, length=2.7, pad=2, width=.65)
        for side in ax.spines.values():
            side.set_linewidth(.7)
        ax.set_xlabel(r"$L_1$", fontsize=13, labelpad=1)
        ax.set_ylabel(r"$L_2$", fontsize=13, labelpad=1)
        ax.text(.5, -.302, f"({chr(97+i)}) {label}", transform=ax.transAxes,
                ha="center", va="top", family="STIXGeneral", fontsize=26)
    return fig


def draw(directory=FRONTS, tasks=TASKS):
    for task in tasks:
        fig = panels(read_front(directory, task))
        try:
            fig.savefig(directory / f"{task}.png", dpi=170, facecolor="white")
        finally:
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=FRONTS)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    draw(args.input, args.tasks)
