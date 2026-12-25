"""Tuned six-seed objective curves and uncertainty in preference order."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
from scipy.spatial import ConvexHull

from .audit import NAMES, TASKS
from .train import METHODS

LABELS = ["HyperNet", "LORPMAN"]
C = ["#125FBB", "#D94E12"]
MARK = ["o", "D"]
INK = "#182C40"
GRAY = "#617083"
GRID = "#DFE7EE"
TRUE = "#273B44"
PREF = "#727E8E"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.edgecolor": "#91A2AF",
        "axes.linewidth": 0.85,
        "xtick.color": "#354D61",
        "ytick.color": "#354D61",
        "axes.labelcolor": INK,
        "axes.axisbelow": True,
        "lines.solid_capstyle": "round",
    }
)


def ellipses(avg, cov):
    # The projection of the ellipse along a unit vector v has radius sqrt(v^T C v).
    angle = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    circle = np.stack([np.cos(angle), np.sin(angle)])
    shapes = []
    for u, c in zip(avg, cov):
        lam, vec = np.linalg.eigh(c)
        shapes.append(u + ((vec * np.sqrt(np.maximum(lam, 0))) @ circle).T)
    return np.asarray(shapes)


def add_band(ax, avg, cov, color):
    # Use one compound polygon, so folds/overlaps do not darken the band.
    shapes = ellipses(avg, cov)
    pieces = []
    for left, right in zip(shapes, shapes[1:]):
        vertices = np.vstack([left, right])
        if np.linalg.matrix_rank(vertices - vertices[0]) < 2:
            continue
        poly = vertices[ConvexHull(vertices).vertices]
        pieces.append(MPath(np.vstack((poly, poly[0])), closed=True))
    if pieces:
        band = PathPatch(
            MPath.make_compound_path(*pieces), fc=color, alpha=0.17, ec="none", lw=0, zorder=1
        )
        ax.add_patch(band)


def legend(fig, mapping, bands=False):
    items = [
        Line2D([], [], color=c, marker=m, ms=6.6, mec="white", mew=0.75, lw=2.35, label=label)
        for c, m, label in zip(C, MARK, LABELS)
    ]
    if mapping:
        items.append(
            Line2D([], [], color=PREF, marker=".", ms=6, lw=1.4, label=r"Preference $0.4\alpha$")
        )
    items.append(tuple(Patch(fc=c, alpha=0.24, ec="none") for c in C))
    if mapping:
        items.append(Line2D([], [], color=TRUE, ls=(0, (4, 3)), lw=1.55, label="True PF (VLMOP1)"))
    labels = [
        item.get_label()
        if not isinstance(item, tuple)
        else ("Mean ± 1 SD" if bands else "1 SD across seeds")
        for item in items
    ]
    fig.legend(
        handles=items,
        labels=labels,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        ncol=len(items),
        fontsize=11.8,
        loc="upper center",
        frameon=False,
        handlelength=2.45,
        columnspacing=2.0,
        borderaxespad=0.5,
    )


def curve(ax, avg, j, size=4.5, lw=2.05, z=5, close=False):
    # Concentric symbols display the two sets of points without a data offset.
    if close:
        size *= 0.78 if j else 1.53
        lw *= 0.73 if j else 1.7
    ax.plot(
        *avg.T,
        color=C[j],
        marker=MARK[j],
        lw=lw,
        ms=size,
        mec="white",
        mew=0.55,
        zorder=z,
        ls=(0, (4, 3)) if close and j else "-",
    )


def front(ax, i):
    if i == 2:
        w = np.linspace(0, 1, 301)
        ax.plot((1 - w) ** 2, w**2, color=TRUE, ls=(0, (4, 3)), lw=1.08, zorder=5.1)


def style(ax):
    ax.tick_params(length=3, labelsize=10)
    ax.grid(lw=0.6, color=GRID, alpha=0.58)
    ax.set_xlabel(r"$L_1$", fontsize=16, labelpad=0)
    ax.set_ylabel(r"$L_2$", fontsize=16, labelpad=1)


def save(fig, out, stem):
    fig.savefig(out / (stem + ".png"), dpi=208, facecolor="white")
    fig.savefig(out / (stem + ".pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


def limits(blocks, t):
    shapes = np.vstack([ellipses(*blocks[t, m][2:4]).reshape(-1, 2) for m in METHODS])
    lo, hi = shapes.min(0), shapes.max(0)
    return np.c_[lo - 0.075 * (hi - lo), hi + 0.075 * (hi - lo)]


def objective(ax, blocks, i, small=False):
    task = TASKS[i]
    if i < 2:
        xlim, ylim = limits(blocks, task)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    else:
        ax.set_xlim(-0.045, 1.055)
        ax.set_ylim(-0.045, 1.055)
    for j, m in enumerate(METHODS):
        _, _, avg, cov, _ = blocks[task, m]
        add_band(ax, avg, cov, C[j])
        curve(ax, avg, j, size=2.25 if small else 5, lw=1.15 if small else 2.1, close=i == 2)
    front(ax, i)
    if small:
        ax.set_facecolor("#FFFFFF")
        for spine in ax.spines.values():
            spine.set_color("#AABAC9")
            spine.set_linewidth(0.7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.04,
            1.03,
            "Detail",
            ha="left",
            va="bottom",
            transform=ax.transAxes,
            color=GRAY,
            fontsize=8.5,
        )
    else:
        style(ax)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))


def overlay(blocks, out, mapping=True):
    if mapping:
        fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.58))
        fig.subplots_adjust(left=0.049, right=0.985, top=0.861, bottom=0.253, wspace=0.215)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.30))
        fig.subplots_adjust(left=0.069, right=0.982, top=0.86, bottom=0.25, wspace=0.223)
    legend(fig, mapping)
    for i, (task, ax) in enumerate(zip(TASKS, axes)):
        ax.text(
            0.5,
            -0.214,
            f"({chr(97 + i)})  {NAMES[i]}",
            transform=ax.transAxes,
            fontsize=15.2,
            ha="center",
            va="center",
            fontfamily="DejaVu Serif",
        )
        if not mapping:
            objective(ax, blocks, i)
            continue
        style(ax)
        stop = max([0.442, 0.60, 1.068][i], limits(blocks, task)[:, 1].max())
        step = [0.1, 0.1, 0.2][i]
        ax.set_xlim(-stop * 0.048, stop)
        ax.set_ylim(-stop * 0.048, stop)
        for axis in [ax.xaxis, ax.yaxis]:
            axis.set_major_locator(MultipleLocator(step))
            axis.set_major_formatter(FormatStrFormatter("%.1f"))
        for j, m in enumerate(METHODS):
            pref, _, avg, cov, sd = blocks[task, m]
            add_band(ax, avg, cov, C[j])
            for p, v in zip(0.4 * pref, avg):
                ax.plot([p[0], v[0]], [p[1], v[1]], lw=0.82, color=C[j], alpha=0.36, zorder=2)
            curve(ax, avg, j, size=3.4 if i < 2 else 4.7, lw=1.8, close=i == 2)
        front(ax, i)
        ax.plot(
            *(0.4 * pref).T, color=PREF, lw=1.3, marker="o", mec="white", mew=0.44, ms=3.8, zorder=6
        )
        if i < 2:
            rect = [[0.061, 0.058, 0.38, 0.344], [0.058, 0.055, 0.258, 0.222]][i]
            ins = ax.inset_axes(rect, zorder=10)
            objective(ins, blocks, i, True)
    foot = (
        "Thin lines link preferences to mean losses. Insets enlarge the two image tasks."
        if mapping
        else "Points are connected in preference order. Both losses are minimized."
    )
    fig.text(
        0.5,
        0.035,
        "6 seeds   ·   20 preferences   ·   " + foot,
        fontsize=11,
        ha="center",
        color=GRAY,
    )
    save(fig, out, "mapping" if mapping else "objectives")


def margins(blocks, out):
    fig, axs = plt.subplots(2, 2, figsize=(12.8, 8.6), sharex=True)
    fig.subplots_adjust(left=0.080, right=0.978, top=0.85, bottom=0.121, hspace=0.17, wspace=0.212)
    legend(fig, False, True)
    for i, task in enumerate(TASKS[:2]):
        axs[0, i].set_title(NAMES[i], fontsize=15, pad=12, fontfamily="DejaVu Serif")
        for k in (0, 1):
            ax = axs[k, i]
            ax.grid(color=GRID, lw=0.7)
            for j, m in enumerate(METHODS):
                pref, _, avg, _, sd = blocks[task, m]
                x = pref[:, 0]
                y = avg[:, k]
                ax.fill_between(
                    x, y - sd[:, k], y + sd[:, k], color=C[j], alpha=0.20, lw=0, zorder=1
                )
                curve(ax, np.c_[x, y], j, size=4.6, close=i == 2)
            ax.set_xlim(-0.016, 1.016)
            ax.xaxis.set_major_locator(MultipleLocator(0.2))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_ylabel("$L_" + str(k + 1) + "$", fontsize=16, labelpad=3)
            if k == 1:
                ax.set_xlabel(r"Preference weight $\alpha_1$", fontsize=11.8, labelpad=4)
    fig.text(
        0.5,
        0.022,
        r"Each shaded interval is the mean ± one sample standard deviation at a fixed preference.   $\alpha_2=1-\alpha_1$.",
        ha="center",
        color=GRAY,
        fontsize=11,
    )
    save(fig, out, "loss-bands")


def training_curves(traces, out):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.775, bottom=0.2, wspace=0.22)
    legend(fig, False, True)
    for i, ax in enumerate(axes):
        ax.set_title(NAMES[i], fontfamily="DejaVu Serif", fontsize=14.2, pad=10)
        ax.set_ylabel("Weighted cross-entropy", fontsize=11.3)
        ax.set_xlabel("Epoch", labelpad=2, fontsize=11)
        ax.grid(lw=0.65, color=GRID)
        ax.xaxis.set_major_locator(MaxNLocator(7, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        for j, m in enumerate(METHODS):
            values = traces[TASKS[i], m]
            steps = np.arange(1, values.shape[1] + 1)
            mean = values.mean(0)
            sd = values.std(0, ddof=1)
            ax.fill_between(steps, mean - sd, mean + sd, color=C[j], lw=0, alpha=0.16)
            curve(ax, np.c_[steps, mean], j, size=4.4, lw=1.95)
    fig.text(
        0.5,
        0.042,
        "Training progress on 4,096 fixed image pairs at five preferences, averaged across six seeds.",
        fontsize=10.8,
        ha="center",
        color=GRAY,
    )
    save(fig, out, "convergence")
