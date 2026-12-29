"""Paired Figure 7 runs. Plot mean observed HV shortfalls on a log axis."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad

from .osd import reference_hv
from .problems import comparison_problem
from .protocol import METHODS, PAPER_REF, PROBLEMS, SEEDS, checkpoints, stem
from .report import DISPLAY, PANEL, validate
from .run_osd import METHOD

SERIES = (*PANEL, METHODS[1], METHOD)
FIELDS = ("x", "y", "fe", "hv", "metadata")
BASE = Path(__file__).resolve().parents[2] / "results" / "mobo"


def reference_area(name):
    """Integrate the continuous front in the same units as the observations."""
    a, b = PAPER_REF
    if name == "ZDT1":
        return a * b - 1 / 3
    if name == "VLMOP1":
        return a * b - 1 / 6
    if name == "VLMOP2":
        return a * b - 1 + reference_hv()
    if name != "RE21":
        raise ValueError(name)
    # Minimize each separable term in a positive weighted sum, clipping at
    # the bounds. x4 leaves its lower bound first. x2 and x4 saturate together.
    problem = comparison_problem(name, PROBLEMS[name])
    s = np.sqrt(2.)

    def point(t):
        v = min(s * t, 3.)
        x = torch.tensor([[max(1., t), max(s, v), s, v]], dtype=torch.float64)
        return problem.evaluate(x).numpy()[0]

    last = point(3.)
    total = (a - last[0]) * (b - last[1])
    for lo, hi in ((1 / s, 1.), (1., 3 / s), (3 / s, 3.)):
        slope = (point(hi)[0] - point(lo)[0]) / (hi - lo)
        total += slope * quad(lambda t: b - point(t)[1], lo, hi)[0]
    return total


def collect(root):
    arrays = {}
    for problem in PROBLEMS:
        for seed in SEEDS:
            tag = stem(problem, METHOD, seed)
            with np.load(root / f"{tag}.npz", allow_pickle=False) as run:
                arrays.update({f"{tag}/{key}": run[key] for key in FIELDS})
    return arrays


def compare(original, osd):
    rows = []
    for name in PROBLEMS:
        optimum = reference_area(name)
        initial = {}
        for method in SERIES:
            source = osd if method == METHOD else original
            gaps = []
            for seed in SEEDS:
                tag = stem(name, method, seed)
                data = {key: source[f"{tag}/{key}"] for key in FIELDS}
                curves, meta = validate(name, method, seed, data)
                design = data["x"][:meta["initial"]]
                np.testing.assert_array_equal(design, initial.setdefault(seed, design))
                gaps.append(optimum - curves["caption"])
            if not np.all(np.asarray(gaps) > 0):
                raise ValueError(f"Non-positive HV gap on {name} for {method}")
            for n, sample in zip(checkpoints(name), np.array(gaps).T):
                mean, se = sample.mean(), sample.std(ddof=1) / np.sqrt(len(sample))
                rows.append((name, method, n, optimum, mean, se, *sample))
            print(f"{name:7s} {method:13s} HV* {optimum:.8f}  "
                  f"gap near 100 FE {np.mean(gaps, axis=0)[np.searchsorted(checkpoints(name), 100)-1]:.6f}  "
                  f"final {mean:.6f} ± {se:.6f}")
    return rows


def plot(rows, folder):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogFormatterSciNotation, LogLocator

    styles = [("#2672ae", "o", "-"), ("#9b5ca6", "s", "--"),
              ("#058471", "^", "-."), ("#71777f", "v", ":"), ("#d54b16", "D", "-")]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.6))
    fig.subplots_adjust(left=.095, bottom=.095, right=.975, top=.87, wspace=.21, hspace=.36)
    for ax, name in zip(axes.flat, PROBLEMS):
        for method, (color, marker, style) in zip(SERIES, styles):
            x, y, se = np.array([(r[2], r[4], r[5]) for r in rows
                                 if r[:2] == (name, method)]).T
            ax.fill_between(x, y - se, y + se, step="post", color=color, alpha=.12, lw=0)
            ax.step(x, y, where="post", lw=1.65, color=color, ls=style,
                    marker=marker, ms=4, markevery=[*range(0, len(x)-2, 5), len(x)-1],
                    mec="white", mew=.45, label=DISPLAY.get(method, method))
        ax.set_title(f"{name}   ·   {PROBLEMS[name]}D", loc="left", size=12, weight="bold")
        ax.set_yscale("log")
        ax.set_xticks([int(x[0]), *([75] if x[0] < 75 else []), 100, 125, 150, 175, 200])
        ax.set_xlim(x[0]-2, 203)
        ax.yaxis.set_major_locator(LogLocator(numticks=8))
        ax.yaxis.set_major_formatter(LogFormatterSciNotation())
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#8792a2")
        ax.set_axisbelow(True)
        ax.tick_params(which="both", labelsize=9, colors="#38485c")
        ax.grid(color="#dae1e7", lw=.7)
        ax.grid(axis="y", which="minor", color="#eff2f6", lw=.45)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               ncol=5, frameon=False, fontsize=9.5, handlelength=2.1, columnspacing=1.4)
    fig.supylabel(r"Hypervolume gap   $HV^* - HV_t$   (log scale)", x=.009, size=11)
    fig.supxlabel("Function evaluations", y=.014, size=11)
    fig.savefig(folder / "log-hv-difference.png", dpi=200)
    fig.savefig(folder / "log-hv-difference.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--runs", type=Path, help="Directory produced by run_osd")
    group.add_argument("--archive", action="store_true", help="Use both checked-in archives")
    parser.add_argument("--output", type=Path, default=BASE)
    args = parser.parse_args()
    data = args.output / "data"
    figures = args.output / "figures"
    data.mkdir(exist_ok=True, parents=True)
    figures.mkdir(exist_ok=True, parents=True)
    with np.load(BASE / "data" / "runs.npz", allow_pickle=False) as baseline:
        if args.archive:
            with np.load(BASE / "data" / "osd-runs.npz", allow_pickle=False) as saved:
                rows = compare(baseline, saved)
        else:
            new = collect(args.runs)
            rows = compare(baseline, new)
            np.savez_compressed(data / "osd-runs.npz", **new)
    with (data / "log-hv-difference.csv").open("w", newline="", encoding="utf8") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(["problem", "method", "fe", "reference_hv", "mean_gap", "se_gap",
                        *(f"gap_seed_{seed}" for seed in SEEDS)])
        table.writerows(rows)
    plot(rows, figures)


if __name__ == "__main__":
    main()
