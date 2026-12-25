"""Four-panel Figure 7 plots, preserving the actual batch grid and seed dispersion."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .protocol import METHODS, PROBLEMS, SEEDS, UPSTREAM, checkpoints

COLORS = {METHODS[0]: "#215FAD", UPSTREAM: "#D9611E", METHODS[2]: "#108757", METHODS[1]: "#654AA8"}
INK = "#172A40"


def render(summary, label, ref, methods, display, output, comparison=False):
    """Draw one mean staircase and one sample-SD band per method."""
    output.mkdir(exist_ok=True, parents=True)
    filename = "updates" if comparison else f"hv-{label}"
    names = dict(display)
    if comparison:
        names[UPSTREAM] = "Upstream update"
        names[METHODS[1]] = "Plus update"
    style = {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#8193A5",
        "axes.linewidth": 0.85,
        "xtick.color": "#394E63",
        "ytick.color": "#394E63",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.7))
        fig.subplots_adjust(left=0.053, right=0.986, bottom=0.245, top=0.798, wspace=0.34)
        for i, (ax, problem) in enumerate(zip(axes, PROBLEMS)):
            fe = np.array(checkpoints(problem))
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFE6EC", linewidth=0.75)
            ax.tick_params(length=3.5, pad=5, labelsize=10.5)
            ax.set_xlim(fe[0] - 2, fe[-1] + 2)
            ax.set_xticks(
                [43, 80, 120, 160, 200] if fe[0] == 43 else [100, 120, 140, 160, 180, 200]
            )
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
            if i == 0:
                ax.set_ylabel("Hypervolume", fontsize=12, labelpad=8)
            for method in methods:
                avg, sd = summary[problem, method, label]
                color = COLORS[method]
                ax.fill_between(
                    fe,
                    np.maximum(0, avg - sd),
                    avg + sd,
                    step="post",
                    color=color,
                    alpha=0.14,
                    lw=0,
                )
                ax.step(fe, avg, where="post", color=color, lw=1.55, zorder=3)
            ax.margins(y=0.075)
            ax.set_xlabel("FE", labelpad=3.5, fontsize=11)
            ax.text(
                0.5,
                -0.34,
                f"({chr(97 + i)}) {problem}",
                transform=ax.transAxes,
                ha="center",
                va="center",
                family="DejaVu Serif",
                fontsize=15,
            )
        handles = [Line2D([], [], color=COLORS[m], lw=2.6, label=names[m]) for m in methods]
        fig.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(0.037, 0.922),
            ncol=len(handles),
            frameon=False,
            fontsize=12.5,
            handlelength=2.1,
            columnspacing=1.8,
            handletextpad=0.6,
        )
        fig.text(
            0.985,
            0.922,
            f"{len(SEEDS)} seeds   ·   mean ± 1 SD   ·   reference ({ref[0]:g}, {ref[1]:g})",
            ha="right",
            va="center",
            fontsize=11.5,
            color="#42576A",
        )
        fig.savefig(output / (filename + ".png"), dpi=200, facecolor="white")
        fig.savefig(output / (filename + ".pdf"), metadata={"CreationDate": None})
        plt.close(fig)
