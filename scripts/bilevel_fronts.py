"""Reproduce the two fronts in Appendix G of Zhang et al. (ICML 2026).

Run from the repository root with LibMOON installed. Use --plot-only to
rebuild the figures and summary from the saved terminal states.
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from libmoon.solver.bilevel import FORUMSolver, MOMLSolver, WCMHGDSolver, WCPenaltySolver

METHODS = {"MOML": MOMLSolver, "FORUM": FORUMSolver,
           "WC-MHGD": WCMHGDSolver, "WC-penalty": WCPenaltySolver}
COUNTS = {"quartic": 26, "circle": 11}
SEEDS = tuple(range(6))
CONFIG = {
    "quartic": {
        "MOML": dict(n_epoch=60, step_size=0.2, inner_steps=12, inner_lr=1.),
        "FORUM": dict(n_epoch=200, step_size=0.1, inner_steps=1, inner_lr=1., rho=1.),
        "WC-MHGD": dict(n_epoch=160, step_size=0.2, inner_steps=1, inner_lr=1.,
                        linear_steps=3, mode="cg", u=4.),
        "WC-penalty": dict(n_epoch=6000, step_size=0.0045, u=10., v=16.),
    },
    "circle": {
        "MOML": dict(n_epoch=60, step_size=0.1, inner_steps=1, inner_lr=1.),
        "FORUM": dict(n_epoch=200, step_size=0.1, inner_steps=1, inner_lr=1., rho=1.),
        "WC-MHGD": dict(n_epoch=140, step_size=0.1, inner_steps=1, inner_lr=1.,
                        linear_steps=2, mode="cg", u=4.),
        "WC-penalty": dict(n_epoch=3200, step_size=0.004, u=10., v=16.),
    },
}


def quartic_lower(x, y):
    return 0.5 * (y[:2] - x).square().sum() + 0.25 * y[2] ** 4


def quartic_upper(x, y):
    common = (y[1] - x[0]).square() + y[2].square()
    return torch.stack(((y[0] - 1).square(), (y[0] - 2).square())) + common


def circle_lower(x, y):
    # Exact angle lift of G(ii). The scalar lower response is y*(x) = x.
    return 0.5 * (y[0] - x[0]).square()


def circle_upper(x, y):
    a, b = y[0].cos(), y[0].sin()
    return (a - 2).square() + torch.stack(((b - 1).square(), (b + 1).square()))


PROBLEMS = {"quartic": (quartic_lower, quartic_upper), "circle": (circle_lower, circle_upper)}


def reference(problem, n=2001):
    """Uniform parameter samples on the exact feasible front, including both ends."""
    t = np.linspace(0., 1., n)
    if problem == "quartic":
        return np.column_stack((t**2, (1 - t)**2))
    if problem == "circle":
        angle = math.atan(0.5) * (1 - 2 * t)
        a, b = 6 - 4 * np.cos(angle), 2 * np.sin(angle)
        return np.column_stack((a - b, a + b))
    raise ValueError(problem)


def starts(problem, seed):
    """Same starts for all methods. Preferences are independent of the draws."""
    n = COUNTS[problem]
    rng = np.random.default_rng([seed, n])
    if problem == "quartic":
        x = rng.uniform(0., 3., (n, 1))
        y = np.column_stack((x + rng.uniform(-0.25, 0.25, (n, 2)), rng.uniform(-0.3, 0.3, n)))
    else:
        x = rng.uniform(-np.pi/2, np.pi/2, (n, 1))
        y = x + rng.uniform(-0.25, 0.25, (n, 1))
    w = np.linspace(0.001, 0.999, n)
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(np.stack([w, 1 - w], 1))


def run_one(job):
    problem, seed, index, name = job
    xs, ys, prefs = starts(problem, seed)
    x, y = xs[index], ys[index]
    solver = METHODS[name](*PROBLEMS[problem], **CONFIG[problem][name])
    guided = name.startswith("WC-")
    out = solver.solve(x, y, prefs[index]) if guided else solver.solve(x, y)
    if guided:
        out = {k: v[0] for k, v in out.items()}
    return dict(problem=problem, seed=seed, index=index, method=name,
                x0=x.tolist(), y0=y.tolist(), **{k: v.tolist() for k, v in out.items()})


def jobs():
    return [(problem, seed, i, name) for problem, n in COUNTS.items()
            for seed in SEEDS for i in range(n) for name in METHODS]


def run(folder, workers):
    torch.set_num_threads(1)
    tasks = jobs()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(run_one, tasks), start=1):
            rows.append(row)
            if i % 40 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} solves complete", flush=True)
    payload = {"config": CONFIG, "torch": str(torch.__version__), "numpy": np.__version__,
               "runs": rows}
    (folder / "runs.json").write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf8")
    return payload


def objectives_at_response(problem, x):
    """Exact lower response, for diagnostics only. No clipping to the Pareto set."""
    if problem == "quartic":
        return np.stack(((x - 1)**2, (x - 2)**2), axis=-1)
    a, b = 6 - 4 * np.cos(x), 2 * np.sin(x)
    return np.stack((a - b, a + b), axis=-1)


def group_runs(payload):
    """Validate every recorded decision, objective pair and lower residual."""
    if payload["config"] != CONFIG:
        raise ValueError("Run settings do not match the script")
    groups = {}
    available = set(jobs())
    for row in payload["runs"]:
        p, s, i, m = (row[k] for k in ("problem", "seed", "index", "method"))
        key = p, s, i, m
        if key not in available:
            raise ValueError(f"Duplicate or unexpected run {key}")
        available.remove(key)
        xs, ys, prefs = starts(p, s)
        np.testing.assert_array_equal(xs[i].numpy(), row["x0"])
        np.testing.assert_array_equal(ys[i].numpy(), row["y0"])
        if m.startswith("WC-"):
            np.testing.assert_allclose(row["prefs"], prefs[i].numpy(), atol=1e-14, rtol=0)
        elif "prefs" in row:
            raise ValueError(f"Unexpected preference for {m}")
        x = torch.tensor(row["x"], dtype=torch.float64)
        y = torch.tensor(row["y"], dtype=torch.float64, requires_grad=True)
        if x.shape != xs[i].shape or y.shape != ys[i].shape:
            raise ValueError(f"Wrong dimensions for {key}")
        lower, upper = PROBLEMS[p]
        h, = torch.autograd.grad(lower(x, y), y)
        values = upper(x, y).detach().numpy()
        if not np.isfinite([*values, h.norm().item(), *x.tolist(), *y.tolist()]).all():
            raise ValueError(f"Nonfinite output for {key}")
        np.testing.assert_allclose(values, row["objectives"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(h.norm().item(), row["residual"], rtol=1e-10, atol=1e-12)
        groups.setdefault((p, m, s), []).append(row)
    if available:
        raise ValueError(f"Missing {len(available)} runs")
    for rows in groups.values():
        rows.sort(key=lambda r: r["index"])
    return groups


def igd(points, front):
    """Mean Euclidean distance from each reference point to its closest output."""
    return float(np.linalg.norm(front[:, None, :] - points[None, :, :], axis=2).min(axis=1).mean())


def coordinates(rows):
    return np.array([row["objectives"] for row in rows])


def summarize(groups):
    summary = {}
    for problem in COUNTS:
        summary[problem] = {}
        ref = reference(problem)
        for method in METHODS:
            scores = []
            for seed in SEEDS:
                rows = groups[problem, method, seed]
                x = np.array([row["x"][0] for row in rows])
                residual = [row["residual"] for row in rows]
                scores.append(dict(seed=seed, igd=igd(coordinates(rows), ref),
                                   igd_response=igd(objectives_at_response(problem, x), ref),
                                   mean_residual=float(np.mean(residual)),
                                   max_residual=float(np.max(residual))))
            stats = {"per_seed": scores}
            for key in ("igd", "igd_response", "mean_residual"):
                values = [score[key] for score in scores]
                stats[key] = dict(mean=float(np.mean(values)), sd=float(np.std(values)))
            stats["max_residual"] = max(score["max_residual"] for score in scores)
            summary[problem][method] = stats
    return summary


COLORS = ("#175aa9", "#cf580e", "#007c6c", "#913c97")
MARKS = ("o", "s", "D", "+")
TITLES = {"quartic": "Quartic lower level", "circle": "Unit circle (angle lift)"}


def draw(folder, groups, summary):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, base = "#192430", "#28343d"
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix",
                         "axes.labelcolor": ink, "text.color": ink, "xtick.color": base,
                         "ytick.color": base, "pdf.fonttype": 42, "font.size": 10.5,
                         "axes.linewidth": 0.8, "axes.edgecolor": "#768493"})

    def frame(ax, problem, label=True):
        front = reference(problem)
        if problem == "quartic":
            ticks, limits = np.arange(0., 1.01, 0.2), [-0.055, 1.09]
        else:
            ticks, limits = np.arange(1.5, 3.51, 0.5), [1.40, 3.58]
        ax.set(xticks=ticks, yticks=ticks, xlim=limits, ylim=limits)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axisbelow(True)
        ax.grid(color="#e4e9ee", linewidth=0.7)
        ax.tick_params(length=3, labelleft=label)
        ax.set_xlabel(r"$F_1$", fontsize=16, labelpad=1)
        if label:
            ax.set_ylabel(r"$F_2$", fontsize=16, labelpad=1)
        ax.plot(*front.T, lw=1.65, c=base, zorder=2, label="Exact PF")

    def marks(ax, data, index, combined):
        color, marker = COLORS[index], MARKS[index]
        size = (8, 5.9, 8, 7.5)[index] if combined else 5.3
        hollow = index in (0, 2) if combined else True
        return ax.plot(*data.T, marker=marker, color=color, markersize=size,
                       markerfacecolor="none" if hollow else color,
                       markeredgewidth=1.6 if index == 3 else 1.2,
                       alpha=0.97 if combined else 0.68, ls="none", zorder=3)[0]

    def save(fig, stem):
        fig.savefig(folder / f"{stem}.png", dpi=260, facecolor="white")
        fig.savefig(folder / f"{stem}.pdf", metadata={"CreationDate": None})
        plt.close(fig)

    folder.mkdir(parents=True, exist_ok=True)
    # A single paired seed keeps superimposed points legible. Use identical axes by row.
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.35))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.82, bottom=0.13, wspace=0.18)
    keys = [Line2D([], [], color=base, linewidth=1.65)]
    for j, (ax, problem) in enumerate(zip(axes, COUNTS)):
        frame(ax, problem)
        ax.set_title(TITLES[problem], fontsize=13.5, weight="semibold", pad=10)
        for i, method in enumerate(METHODS):
            key = marks(ax, coordinates(groups[problem, method, 0]), i, True)
            if j == 0:
                keys.append(key)
    fig.legend(keys, ["Exact PF", *METHODS], ncol=5, frameon=False, handletextpad=0.5,
               columnspacing=1.8, fontsize=11.5, loc="upper center", bbox_to_anchor=(0.5, 0.99))
    save(fig, "pf_seed0")

    fig, axes = plt.subplots(2, 4, figsize=(14.2, 8.55))
    fig.subplots_adjust(left=0.086, right=0.985, top=0.89, bottom=0.095, wspace=0.10, hspace=0.35)
    for j, problem in enumerate(COUNTS):
        for i, method in enumerate(METHODS):
            ax = axes[j, i]
            frame(ax, problem, i == 0)
            if j == 0:
                ax.set_title(method, fontsize=15.5, color=COLORS[i], weight="semibold", pad=12)
            pts = np.concatenate([coordinates(groups[problem, method, s]) for s in SEEDS])
            marks(ax, pts, i, False)
            stat = summary[problem][method]["igd"]
            ax.text(0.5, 0.955, f"IGD   {stat['mean']:.4f} ± {stat['sd']:.4f}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=10, color=base,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.95))
        center = sum(axes[j, 0].get_position().intervaly) / 2
        fig.text(0.018, center, TITLES[problem], rotation=90, ha="center", va="center",
                 weight="semibold", fontsize=13)
    fig.text(0.53, 0.015, "Solid line  —  exact PF      ·      Markers  —  terminal objectives, seeds 0–5"
             "      ·      IGD  —  mean ± SD across seeds", ha="center", va="bottom", fontsize=11)
    save(fig, "pf_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/bilevel"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    if args.plot_only:
        payload = json.loads((args.output / "runs.json").read_text(encoding="utf8"))
    else:
        payload = run(args.output, args.workers)
    groups = group_runs(payload)
    stats = summarize(groups)
    draw(args.output / "figures", groups, stats)
    out = json.dumps(stats, indent=2, allow_nan=False) + "\n"
    (args.output / "summary.json").write_text(out, encoding="utf8")
    for p, methods in stats.items():
        for name, row in methods.items():
            print(f"{p:8} {name:11} IGD {row['igd']['mean']:.6f} ± {row['igd']['sd']:.6f}"
                  f"   response {row['igd_response']['mean']:.6f} ± {row['igd_response']['sd']:.6f}"
                  f"   residual {row['mean_residual']['mean']:.3g}   max {row['max_residual']:.3g}")


if __name__ == "__main__":
    main()
