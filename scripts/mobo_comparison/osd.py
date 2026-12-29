"""Reproduce the MOBO-OSD VLMOP2 runs and plot observed hypervolume gaps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from pymoo.indicators.hv import HV

from examples.mobo_osd import run


def reference_hv():
    # Integrate 1 - f2(t) w.r.t. f1(t), then include the rightmost strip.
    area, _ = quad(lambda t: 8 * t * np.exp(-4 * (t**2 + (1 - t)**2)), 0., 1.)
    return area + np.exp(-4.)


def _run(job):
    folder, seed = job
    result = run(folder / f"seed-{seed}", seed)
    print(seed, result["primary_hv"], flush=True)


def report(root, destination):
    import matplotlib.pyplot as plt
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    optimum = reference_hv()
    hv = HV(ref_point=np.ones(2))
    counts = np.arange(20, 201, 4)
    series, rows, fronts = [], [], []
    for seed in range(1, 11):
        folder = root / f"seed-{seed}"
        stats = json.loads((folder / "result.json").read_text(encoding="utf8"))
        with np.load(folder / "observations.npz") as archive:
            x, y = archive["x"], archive["y"]
        if (x.shape != (200, 5) or y.shape != (200, 2) or stats["seed"] != seed
                or stats["method"] != "mobo_osd" or stats["attempted"] != 200
                or stats["failed"] or stats["batch"] != 4 or stats["initial"] != 20):
            raise ValueError(f"Incomplete or mismatched run for seed {seed}")
        offset = np.array([1., -1.]) / np.sqrt(5.)
        np.testing.assert_allclose(y, 1 - np.exp(-((x[:, None] - offset[:, None])**2).sum(axis=2)))
        curve = np.array([hv(y[:n]) for n in counts])
        np.testing.assert_allclose(curve, [stats["hv"][str(n)] for n in counts])
        if np.any(np.diff(curve) < -1e-12) or curve.max() >= optimum:
            raise ValueError("Invalid HV history")
        series.append(optimum - curve)
        rows.extend((seed, n, value, optimum - value) for n, value in zip(counts, curve))
        idx = NonDominatedSorting().do(y, only_non_dominated_front=True)
        fronts.append(y[idx])
    destination.mkdir(exist_ok=True, parents=True)
    with (destination / "vlmop2.csv").open("w", newline="", encoding="utf8") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(["seed", "evaluations", "hypervolume", "hv_gap"])
        table.writerows(rows)
    gaps = np.array(series)
    mean = gaps.mean(axis=0)
    se = gaps.std(axis=0, ddof=1) / np.sqrt(len(gaps))
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.45), layout="constrained")
    left.fill_between(counts, mean - se, mean + se, color="#276693", alpha=.18)
    left.plot(counts, mean, color="#195884", lw=2, label="Mean ± 1 SE (10 seeds)")
    left.set(yscale="log", xlabel="Objective evaluations", ylabel="Hypervolume gap",
             xticks=[20, 50, 100, 150, 200], title="VLMOP2  ·  Batch size 4")
    left.legend(frameon=False)
    t = np.linspace(0., 1., 501)
    right.plot(1 - np.exp(-4 * t**2), 1 - np.exp(-4 * (1 - t)**2),
               color="#c55429", label="True front")
    right.scatter(*fronts[0].T, s=13, color="#195884", label="200 evaluations (seed 1)")
    right.set(xlabel="$f_1$", ylabel="$f_2$", title="Observed nondominated solutions")
    right.legend(frameon=False, loc="lower left", fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.savefig(destination / "vlmop2.png", dpi=220)
    plt.close(fig)
    for i in (0, 20, 45):
        print(f"{counts[i]} FE: HV {optimum - mean[i]:.7f}, gap {mean[i]:.7f}, SE {se[i]:.7f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("results/mobo/osd"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(_run, [(args.runs, seed) for seed in range(1, 11)]))
    report(args.runs, args.report)
