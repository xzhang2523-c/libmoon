"""Compare MOEA/D, NSGA-II and SMS-EMOA on paired, fixed-budget designs."""

import argparse
import csv
from pathlib import Path

import numpy as np
from pymoo.indicators.hv import HV

from libmoon.solver.moea import MOEA_METHODS, solve_moea
from libmoon.solver.value_only_ea import paired_initial_design
from libmoon.util import get_problem


POP = 45  # 44 lattice partitions for two objectives, 8 for three
BUDGET = 1800
LABELS = {"moead": "MOEA/D", "nsga2": "NSGA-II", "smsemoa": "SMS-EMOA"}
TASKS = {
    "ZDT1": (dict(n_var=10), [1.1, 1.1]),
    "VLMOP2": (dict(n_var=10), [1., 1.]),
    "DTLZ2": (dict(n_obj=3), [1.2, 1.2, 1.2]),
}


def compare(seeds=range(5), budget=BUDGET):
    """Return one row per run and checkpoint, without re-evaluating a decision."""
    rows = []
    for task, (kwargs, ref) in TASKS.items():
        problem = get_problem(task, **kwargs)
        indicator = HV(ref_point=np.asarray(ref))
        for seed in seeds:
            initial = paired_initial_design(problem.n_var, POP, seed)
            for method in MOEA_METHODS:
                result = solve_moea(problem, method, population_size=POP, seed=seed,
                                    budget=budget, reference=ref, initial_design=initial)
                values = result["evaluated_y"]
                counts = [*range(POP, budget, POP), budget]
                hv = np.asarray([indicator(values[:n]) for n in counts])
                np.testing.assert_allclose(hv[-1], result["hypervolume"], atol=1e-10)
                if not np.isfinite(hv).all() or np.any(np.diff(hv) < -1e-10):
                    raise ArithmeticError("Invalid cumulative hypervolume")
                rows.extend((task, method, seed, n, v) for n, v in zip(counts, hv))
                print(task, method, seed, f"HV {hv[-1]:.5f}", flush=True)
    return rows


def plot(rows, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    colors = ["#205da4", "#c4510d", "#007663"]
    for ax, (task, (_, ref)) in zip(axes, TASKS.items()):
        for method, color, marker in zip(MOEA_METHODS, colors, ["o", "s", "^"]):
            data = {(s, n): v for t, m, s, n, v in rows if (t, m) == (task, method)}
            seeds = sorted({s for s, _ in data})
            x = sorted({n for _, n in data})
            curves = np.array([[data[s, n] for n in x] for s in seeds])
            mean, sd = curves.mean(0), curves.std(0, ddof=1)
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.12, lw=0)
            ax.plot(x, mean, label=LABELS[method], color=color, marker=marker,
                    markevery=5, ms=4, lw=1.65)
            print(f"{task:8} {LABELS[method]:9} {mean[-1]:.5f} ± {sd[-1]:.5f}")
        ax.set_title(f"{task}  ·  {len(ref)} objectives", fontsize=12)
        ax.set_xlabel("Objective evaluations")
        ax.set_xlim(0, max(x))
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.grid(True, lw=0.5, color="#d4dce4")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Hypervolume")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(dest / "hypervolume.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = compare()
    with (args.output / "hypervolume.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["task", "method", "seed", "evaluations", "hypervolume"])
        writer.writerows(rows)
    plot(rows, args.output)


if __name__ == "__main__":
    main()
