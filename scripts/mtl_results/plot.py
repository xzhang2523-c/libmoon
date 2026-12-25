"""Draw a compact overview for GitHub from the same scores as the tables."""

from math import ceil, floor

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .report import METHODS, NAMES

INK = "#132944"
MUTED = "#486078"
GRID = "#dbe4ed"
BLUE = "#295bb7"
TEAL = "#007c77"
AMBER = "#c45414"


def panel(fig, bounds, task, methods, heading):
    ax = fig.add_axes(bounds)
    ax.set_ylim(len(methods) - .5, -.5)
    ax.set_yticks(range(len(methods)), [METHODS[m] for m in methods], color=INK, fontsize=11)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.tick_params(length=0, pad=8)
    ax.tick_params(axis="x", labelcolor=MUTED, labelsize=10)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    for y in range(len(methods)):
        if y % 2 == 0:
            ax.axhspan(y - .5, y + .5, facecolor="#f3f7fb", zorder=-1)
    ax.text(0, 1.09, NAMES[task], transform=ax.transAxes, color=INK, weight="bold", fontsize=13)
    ax.text(1.07, 1.09, heading, transform=ax.transAxes, color=MUTED, fontsize=10.5)
    return ax


def plot(summary, path):
    fig = plt.figure(figsize=(14, 7.8), facecolor="white")
    fig.text(.027, .94, "Both labels correct (%)", weight="bold", fontsize=18, color=INK)
    fig.text(.973, .94, "Test accuracy   /   mean ± sample SD over 3 seeds",
             ha="right", fontsize=12, color=MUTED)
    for i, task in enumerate(("mnist", "fashion")):
        methods = summary[task]
        ax = panel(fig, [.09 + .487 * i, .636, .28, .19], task, methods, "Mean ± SD")
        scores = [v[3] for v in methods.values()]
        low = floor(min(m - sd for m, sd in scores) - .35)
        high = ceil(max(m + sd for m, sd in scores) + .35)
        ax.set_xlim(low, high)
        for y, (avg, sd) in enumerate(scores):
            ax.errorbar(avg, y, xerr=sd, color=BLUE, fmt="o", ms=8.5, capsize=5, lw=2, capthick=1.6)
            ax.text(1.07, y, f"{avg:.2f} ± {sd:.2f}", transform=ax.get_yaxis_transform(),
                    va="center", color=INK, fontsize=11.5)
    fig.add_artist(Line2D([.027, .973], [.548, .548], transform=fig.transFigure, color=GRID))
    fig.text(.027, .48, "Group gaps (percentage points)", weight="bold", fontsize=18, color=INK)
    keys = [(1, "Demographic parity", TEAL, "o"), (4, "Equalized odds", AMBER, "D")]
    handles = [Line2D([], [], marker=marker, color=c, label=label, lw=0, ms=8)
               for _, label, c, marker in keys]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.981, .492),
               frameon=False, ncols=2, fontsize=12, labelcolor=INK, handletextpad=.2)
    for i, task in enumerate(("credit", "adult", "compas")):
        methods = summary[task]
        ax = panel(fig, [.09 + .325 * i, .127, .17, .246], task, methods, "Acc. %")
        high = max(values[k][0] for values in methods.values() for k, *_ in keys)
        ax.set_xlim(0, ceil(high * 1.08))
        for y, values in enumerate(methods.values()):
            ax.plot([values[1][0], values[4][0]], [y, y], color="#abbacb", lw=2)
            for k, _, color, marker in keys:
                ax.scatter(values[k][0], y, color=color, marker=marker, edgecolor="white", s=85, zorder=3)
            ax.text(1.07, y, f"{values[0][0]:.2f}", transform=ax.get_yaxis_transform(),
                    va="center", color=INK, fontsize=11.5)
    fig.text(.027, .026, "Lower gaps indicate closer group rates. Each panel uses its own scale.",
             color=MUTED, fontsize=11)
    fig.text(.973, .026, "LibMOON+    /    5 datasets    /    63 runs", ha="right", color=MUTED, fontsize=11)
    fig.savefig(path, dpi=170)
    plt.close(fig)
