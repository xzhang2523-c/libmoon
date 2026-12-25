"""Plot measured checkpoints and seed-zero objectives without interpolation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from libmoon.util.problems import get_problem
from scripts.mobo_comparison.protocol import PROBLEMS, SEEDS, SOURCE_REF

from .run import BUDGET, FE, METHODS, STARTS

COLORS = ("#205EAD", "#D85A19", "#078159")
MARKERS = ("o", "x", "^")
LINES = ("-", "--", (0, (2, 1)))
INK = "#172A40"


def reference_front(name):
    if name == "ZDT1":
        t = np.linspace(0.0, 1.0, 500)
        return np.column_stack([t, 1 - np.sqrt(t)])
    if name.startswith("VLMOP"):
        return get_problem(name, n_var=PROBLEMS[name]).get_pf(500)
    return None


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=210, facecolor="white")
    fig.savefig(directory / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def caption(ax, i, name, offset):
    ax.text(
        0.5,
        offset,
        f"({chr(97 + i)}) {name}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        family="DejaVu Serif",
        fontsize=15,
    )


def hv_plot(summary, directory):
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.7))
    fig.subplots_adjust(left=0.054, right=0.985, bottom=0.245, top=0.798, wspace=0.33)
    for i, (ax, name) in enumerate(zip(axes, PROBLEMS)):
        for method, color, line in zip(METHODS, COLORS, LINES):
            avg, sd = summary[name, method]
            ax.fill_between(
                FE,
                np.maximum(avg - sd, 0),
                avg + sd,
                step="post",
                color=color,
                alpha=0.14,
                linewidth=0,
            )
            ax.step(FE, avg, where="post", label=method, color=color, lw=1.85, ls=line)
            ax.plot(BUDGET, avg[-1], marker="o", ms=4.2, color=color)
        ax.set_xlim(-50, BUDGET + 110)
        ax.set_xticks(FE[::10])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
        ax.grid(axis="y", color="#DFE6EC", lw=0.75)
        ax.set_xlabel("Function evaluations")
        caption(ax, i, name, -0.34)
    axes[0].set_ylabel("Archive hypervolume", fontsize=12, labelpad=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.035, 0.92),
        ncol=len(METHODS),
        frameon=False,
        fontsize=12.5,
    )
    fig.text(
        0.985,
        0.92,
        f"{len(SEEDS)} seeds   ·   mean ± 1 SD   ·   reference "
        f"({SOURCE_REF[0]:g}, {SOURCE_REF[1]:g})",
        ha="right",
        va="center",
        fontsize=11.5,
        color="#42576A",
    )
    save(fig, directory, "hv")


def front_plot(fronts, terminal, directory):
    fig, rows = plt.subplots(2, 4, figsize=(15.5, 7.9), sharex="col", sharey="col")
    fig.subplots_adjust(left=0.078, right=0.985, bottom=0.14, top=0.87, hspace=0.15, wspace=0.29)
    seed = SEEDS[0]
    for i, name in enumerate(PROBLEMS):
        pf = reference_front(name)
        for row, ax in enumerate(rows[:, i]):
            ax.grid(color="#E6EBF0", lw=0.65)
            if pf is not None:
                ax.plot(*pf.T, color="#586875", lw=1.3, zorder=1)
            for method, color, marker in zip(METHODS, COLORS, MARKERS):
                if row and method == "Sobol":
                    continue
                key = name, method, seed
                pairs = terminal[key] if row else np.asarray(fronts[key])[:, 1:]
                ax.plot(
                    *pairs.T,
                    ls="none",
                    marker=marker,
                    mfc="none",
                    color=color,
                    markersize=7.8 if row else 4.4,
                    mew=1.55 if row else 1.0,
                    alpha=1.0 if row else 0.84,
                )
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.margins(0.055, 0.065)
        rows[1, i].set_xlabel("$f_1$", fontsize=13, labelpad=1)
        caption(rows[1, i], i, name, -0.35)
    for row, label in enumerate(("Nondominated queries", f"Final {STARTS} iterates")):
        rows[row, 0].set_ylabel("$f_2$", fontsize=13)
        fig.text(
            0.018,
            rows[row, 0].get_position().y0 + rows[row, 0].get_position().height / 2,
            label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=12.5,
            weight="normal",
        )
    handles = [
        Line2D([], [], label=m, color=c, marker=k, ls="none", mfc="none", markersize=8, mew=1.5)
        for m, c, k in zip(METHODS, COLORS, MARKERS)
    ]
    handles.append(Line2D([], [], label="True Pareto front (except RE21)", color="#586875"))
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.04, 0.946),
        ncol=4,
        fontsize=12,
        frameon=False,
        handletextpad=0.45,
    )
    fig.text(
        0.985,
        0.946,
        f"Seed {seed}   ·   {BUDGET:,} evaluations per method",
        ha="right",
        va="center",
        fontsize=11.5,
        color="#42576A",
    )
    save(fig, directory, "fronts")


def render(summary, fronts, terminal, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#8193A5",
            "axes.linewidth": 0.85,
            "xtick.color": "#394E63",
            "ytick.color": "#394E63",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
        }
    ):
        hv_plot(summary, directory)
        front_plot(fronts, terminal, directory)
