"""Plot the same nine scalarizations as the LibMOON+ gallery."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from libmoon.util.constant import get_agg_func


def main():
    grid = np.linspace(0.001, 1.0, 181)  # COSMOS needs a nonzero objective vector.
    a, b = np.meshgrid(grid, grid)
    losses = np.column_stack([a.ravel(), b.ravel()])
    weights = np.broadcast_to([0.7, 0.3], losses.shape)
    names = ("LS", "Tche", "mTche", "STche", "SmTche", "AASF", "PNorm", "PBI", "COSMOS")
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "libmoon", "font.size": 11})
    fig, axes = plt.subplots(3, 3, figsize=(9, 8.7), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, names):
        scores = get_agg_func(name)(losses, weights).reshape(a.shape)
        if not np.isfinite(scores).all():
            raise ValueError(name)
        levels = np.linspace(scores.min(), scores.max(), 11)[1:-1]
        ax.contour(a, b, scores, levels, colors="#136b87", linewidths=1.45)
        ax.scatter([0.7], [0.3], color="#cd5626", s=44, edgecolor="white", zorder=4)
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1],
               yticks=[0, 0.5, 1], facecolor="#f4f9fb")
        ax.set_title(name, loc="left", color="#163558", weight="bold", fontsize=13)
        ax.tick_params(colors="#435a6a", length=3)
        for spine in ax.spines.values():
            spine.set_color("#a4bbc7")
    fig.supxlabel("Objective 1", fontsize=13, y=0.02)
    fig.supylabel("Objective 2", fontsize=13, x=0.02)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.09, top=0.95,
                        hspace=0.28, wspace=0.08)
    target = Path(__file__).with_name("contours.svg")
    fig.savefig(target, metadata={"Date": None})
    svg = target.read_text(encoding="utf-8")
    target.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
