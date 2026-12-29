"""Plot a matched Multi-MNIST experiment without training or downloading data."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


STYLES = {"exact": ("DREAM Exact", "#155ca5", "-"),
          "step": ("DREAM Step", "#bf4b16", "--"),
          "fedavg": ("FedAvg", "#00796b", "-.")}


def load_runs(directory):
    runs = {}
    keys = ("problem", "clients", "client_sizes", "seed", "rounds", "partition",
            "alpha", "local_steps", "batch_size", "train", "test", "local_lr", "server_lr")
    for method in STYLES:
        run = json.loads((directory / f"FMOL-MULTIMNIST-0-{method}.json").read_text())
        if run["method"] != method or run["problem"] != "FMOL-MULTIMNIST":
            raise ValueError("Unexpected experiment")
        if runs and any(run[k] != runs["exact"][k] for k in keys):
            raise ValueError("Only compare matched experiments")
        if [r["round"] for r in run["history"]] != list(range(run["rounds"] + 1)):
            raise ValueError("Missing communication round")
        runs[method] = run
    return runs


def plot(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    fig.subplots_adjust(left=.075, bottom=.17, right=.975, top=.72, wspace=.22)
    ink = "#16334e"
    fig.text(.027, .902, "Federated Multi-MNIST", color=ink, fontsize=19, weight="bold")
    r = runs["exact"]
    fig.text(.028, .827, f"{r['clients']} clients   /   {r['local_steps']} local steps   /   "
             f"Dirichlet α = {r['alpha']}   /   Seed {r['seed']}", color="#485f76", fontsize=11)
    for method, (label, color, style) in STYLES.items():
        history = runs[method]["history"]
        losses = np.array([r["loss"] for r in history])
        accuracy = np.array([r["accuracy"] for r in history])
        axes[0].plot(*losses.T, color=color, ls=style, lw=1.8, alpha=.92)
        axes[0].scatter(*losses[-1], color=color, edgecolor="white", s=66, zorder=5)
        axes[1].plot(accuracy.mean(1), color=color, ls=style, lw=2.2, label=label)
    axes[0].set(xlabel="Left digit loss", ylabel="Right digit loss")
    axes[1].set(xlabel="Communication round", ylim=(0, 1), xlim=(0, r["rounds"]))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax, title in zip(axes, ["Test loss by task  ·  dots mark the last round",
                                "Mean test accuracy across both tasks"]):
        ax.set_title(title, color=ink, weight="bold", fontsize=12, loc="left", pad=12)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#dce6ee", linewidth=.8)
        ax.tick_params(colors="#445d75", length=0, pad=7)
        ax.xaxis.label.set_color(ink)
        ax.yaxis.label.set_color(ink)
    fig.legend(loc="upper right", bbox_to_anchor=(.99, .973), frameon=False,
               handlelength=2.5, ncol=3, fontsize=10.5, labelcolor=ink)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/federated"))
    parser.add_argument("--out", type=Path, default=Path("fmol-multimnist.png"))
    args = parser.parse_args()
    plot(load_runs(args.directory), args.out)
