"""Draw all five preference models on the same client radar."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from libmoon.problem.federated import FMOL_PROBLEMS
from libmoon.visulization.federated import client_radar


NAMES = {"FMOL-MULTIMNIST": "Multi-MNIST", "FMOL-2MNIST-FMNIST": "2MNIST + FMNIST",
         "FMOL-CIFAR100": "CIFAR-100", "FMOL-CELEBA": "CelebA"}


def load_profiles(directory, problem):
    runs = []
    keys = ("problem", "method", "clients", "seed", "partition", "alpha", "rounds",
            "local_steps", "batch_size", "held_out", "server_lr")
    tasks = len(FMOL_PROBLEMS[problem][0])
    for s in range(1, 6):
        path = directory / f"{problem}-s{s}.json"
        run = json.loads(path.read_text(encoding="utf8"))
        run.setdefault("server_lr", 1.)  # Original fixed-rate archives.
        if run["solution"] != s or run["problem"] != problem:
            raise ValueError("Unexpected experiment")
        if runs and any(run[k] != runs[0][k] for k in keys):
            raise ValueError("Only compare matching client splits and budgets")
        if (len(run["held_out"]) != run["clients"] or min(run["held_out"]) < 1
                or len(run["preference"]) != tasks
                or np.shape(run["accuracy"]) != (run["clients"], tasks)):
            raise ValueError("Inconsistent client or task count")
        runs.append(run)
    return runs


def profile_figure(runs, *, order="id", task=None, radius_limit=1.):
    first = runs[0]
    data = np.array([r["accuracy"] for r in runs])
    tasks = data.shape[2]
    if task is not None and not 1 <= task <= tasks:
        raise ValueError("Task indices start at one and cannot exceed the number of tasks")
    if not np.isfinite(data).all() or data.min() < 0 or data.max() > 1:
        raise ValueError("Expected finite per-task accuracies between zero and one")
    values = data.mean(2) if task is None else data[:, :, task - 1]
    labels = []
    for run in runs:
        k = run["solution"]
        if tasks == 40:
            pref = f"Attributes {8*k - 7}–{8*k}"
        elif tasks == 3 and np.allclose(run["preference"], 1/3):
            pref = "Equal weights"
        else:
            pref = " / ".join(f"{v:g}" for v in run["preference"])
        labels.append(f"S{k}    {pref}")
    metric = f"Mean of {tasks} tasks" if task is None else f"Task {task}"
    method = {"step": "DREAM Step", "exact": "DREAM Exact", "fedavg": "FedAvg"}[first["method"]]
    return client_radar(values, labels, order=order, radius_limit=radius_limit,
                        title=f"{NAMES[first['problem']]}   /   Five preference models",
                        subtitle=f"{method}    •    {first['clients']} clients    •    "
                                 f"{first['rounds']} rounds    •    {metric}    •    Seed {first['seed']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=NAMES, default="FMOL-MULTIMNIST")
    parser.add_argument("--directory", type=Path, default=Path("results/federated/profiles"))
    parser.add_argument("--out", type=Path, default=Path("client-radar.png"))
    parser.add_argument("--order", choices=["winner", "id"], default="id")
    parser.add_argument("--radius-limit", type=float, default=1., help="Magnify the plot only")
    parser.add_argument("--task", type=int, help="One-based task number. Default averages all tasks.")
    args = parser.parse_args()
    fig = profile_figure(load_profiles(args.directory, args.problem), order=args.order,
                         task=args.task, radius_limit=args.radius_limit)
    fig.savefig(args.out, dpi=180, facecolor="white")
    plt.close(fig)
