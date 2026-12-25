"""Validate returns and the shared sigma, then render all three methods."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from libmoon.problem.morl.pgmorl import environment_contract
from . import (BATCH, CANDIDATES, COUNT, ENDPOINTS, EVALUATIONS, EXTRA_UPDATES,
               RAYS, SEEDS, TASKS, UPDATES, angles)
from .pmgda import REL_TOL, select

ROOT = Path(__file__).resolve().parents[2] / "results" / "morl" / "three-task"
NAMES = {f"MO-{task}-v2": task for task in TASKS}
START = "<!-- BEGIN measured returns -->"
END = "<!-- END measured returns -->"
METHODS = ("ls", "mtche", "pmgda")
TRACE = ("selection", "active", "decrease")


def check_decisions(record, key, pairs, count, sigma):
    name, method, ray, _ = key
    probes = np.asarray(record["selection"], dtype=float)
    if (probes.shape != (count, 3) or not np.isfinite(probes).all()
            or (probes[:, 2] < 1).any() or (probes[:, 2] > 500).any()
            or (NAMES[name] in ("Ant", "Swimmer") and (probes[:, 2] != 500).any())):
        raise ValueError(f"Invalid selection rollout for {key}")
    if not np.array_equal(probes[-(EVALUATIONS - 1):, :2], pairs[:-1]):
        raise ValueError(f"Selection and evaluation disagree for {key}")
    w = np.asarray(record["weights"])
    if method == "mtche":
        expected = (w[1] * probes[:, 0] > w[0] * probes[:, 1]).astype(int)
        if not np.array_equal(expected, record["active"]):
            raise ValueError(f"Return-based selection mismatch for {key}")
    if method == "pmgda":
        if sigma != record["sigma"] or len(record["decrease"]) != count:
            raise ValueError(f"Wrong shared sigma or correction history for {key}")
        unit = w / np.linalg.norm(w)
        returns = probes[:, :2]
        dist = np.linalg.norm(returns - np.maximum(returns @ unit, 0)[:, None] * unit, axis=1)
        prediction = dist <= REL_TOL * np.linalg.norm(returns, axis=1)
        for inside, decrease in zip(prediction, record["decrease"]):
            if inside != (decrease is None):
                raise ValueError(f"Wrong return-based PMGDA branch for {key}")
            if not inside and not sigma - 1e-8 <= decrease <= 1 + 1e-8:
                raise ValueError(f"Eq. 14 violation for {key}")


def summarize(records, sigma, *, continued=True):
    """Average evaluations within a seed, then report mean and sample SD across seeds."""
    by_run = {}
    if sigma not in CANDIDATES:
        raise ValueError("Unknown sigma")
    last = UPDATES + EXTRA_UPDATES if continued else UPDATES
    expected = list(range(last - EVALUATIONS + 1, last + 1))
    for record in records:
        name, ray, seed = record["environment"], record["ray"], record["seed"]
        method = record["method"]
        key = name, method, ray, seed
        if (name not in NAMES or method not in METHODS or ray not in range(COUNT)
                or seed not in SEEDS or key in by_run):
            raise ValueError(f"Unexpected or duplicate run {key}")
        contract = environment_contract(name)
        if (not np.allclose(record["weights"], RAYS[NAMES[name]][ray], rtol=0, atol=1e-14)
                or record["steps"] != BATCH * last
                or record["xml_sha256"] != contract["xml_sha256"]):
            raise ValueError(f"Incorrect ray, budget or task asset for {key}")
        if continued:
            restart = record["continuation"]
            if (restart["initial_steps"] != UPDATES * BATCH or restart["seed"] != seed + UPDATES
                    or not restart["frozen_observation_stats"] or not restart["optimizer_reset"]):
                raise ValueError(f"Inconsistent warm start for {key}")
        rows = record["evaluations"]
        if [r["update"] for r in rows] != expected:
            raise ValueError(f"Wrong evaluation window for {key}")
        if not all(1 <= r["length"] <= contract["max_episode_steps"] for r in rows):
            raise ValueError(f"Invalid episode length for {key}")
        pairs = np.asarray([r["returns"] for r in rows], dtype=float)
        if pairs.shape != (EVALUATIONS, 2) or not np.isfinite(pairs).all():
            raise ValueError(f"Expected two finite returns per episode for {key}")
        if method != "ls":
            check_decisions(record, key, pairs, EXTRA_UPDATES if continued else UPDATES, sigma)
        by_run[key] = pairs.mean(axis=0)

    result = {}
    for name, task in NAMES.items():
        result[task] = {}
        for method in METHODS:
            try:
                values = np.array([[by_run[name, method, ray, seed] for seed in SEEDS]
                                   for ray in range(COUNT)])
            except KeyError as exc:
                raise ValueError(f"Missing run {exc}") from exc
            result[task][method] = values.mean(axis=1), values.std(axis=1, ddof=1)
    return result


def table(summary, sigma, scores):
    lines = [START, "", f"**Shared PMGDA setting — $\\sigma={sigma}$** for all three tasks. "
             "Each entry gives the mean ± sample standard deviation across three seeds. "
             "Select a task heading to open its full-size figure."]
    for task in TASKS:
        left, right = ENDPOINTS[task]
        lines += ["", f"### [MO-{task}](mo-{task.lower()}.png)", "",
                  f"The estimated PG-MORL endpoints are {left} and {right}. "
                  f"The angular increment is {math.degrees(angles(task)[0]-angles(task)[1]):.2f}°.",
                  "", "| Angle | Ray $(w_1,w_2)$ | LS | mTche | PMGDA |",
                  "|--:|:--|--:|--:|--:|"]
        for i, (a, b) in enumerate(RAYS[task]):
            row = [f"{math.degrees(angles(task)[i]):.2f}°", f"({a:.4f}, {b:.4f})"]
            for method in METHODS:
                mean, sd = summary[task][method]
                row.append("<br>".join(f"{('L₁', 'L₂')[k]} {v:.2f} ± {s:.2f}"
                                       for k, (v, s) in enumerate(zip(mean[i], sd[i]))))
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", "### Shared sigma selection", "",
              "Higher validation scores are better. All three tasks contribute equally.", "",
              "| $\\sigma$ | Ant | HalfCheetah | Swimmer | Mean ↑ |", "|--:|--:|--:|--:|--:|"]
    for s in CANDIDATES:
        row = [str(s), *(f"{v:.5f}" for v in scores[s])]
        if s == sigma:
            row = [f"**{value}**" for value in row]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines + ["", END])


def draw(ax, task, summary):
    """Use common raw-return coordinates for all series and the six rays."""
    radius = max(np.linalg.norm(mean, axis=1).max() for mean, _ in summary.values()) * 1.045
    for ray in np.asarray(RAYS[task]):
        x, y = max(1., radius) * ray / np.linalg.norm(ray)
        ax.plot([0, x], [0, y], color="#575757", linewidth=0.95, ls="--", zorder=1)
    styles = [("ls", "LS", "#dc7700", "o", 6.3),
              ("mtche", "mTche", "#1265b5", "o", 4.2),
              ("pmgda", "PMGDA", "#b32265", "D", 4.6)]
    for k, (key, label, color, marker, size) in enumerate(styles):
        mean, sd = summary[key]
        ax.errorbar(*mean.T, xerr=sd[:, 0], yerr=sd[:, 1], label=label, fmt=marker + "-",
                    color=color, markerfacecolor=color if key != "ls" else "white",
                    linewidth=1.45, markersize=size, elinewidth=1.0, capsize=2,
                    markeredgewidth=1., zorder=k+2)
    ax.set_title(f"MO-{task}", fontsize=14, pad=28)
    ax.set_xlabel(r"$L_1$", fontsize=15, labelpad=2)
    ax.set_ylabel(r"$L_2$", fontsize=15, labelpad=2)
    ax.tick_params(labelsize=9)
    # Equal physical units preserve the angular spacing, even on Swimmer.
    low = min(0., min((mean - sd).min() for mean, sd in summary.values()))
    high = max(radius, max((mean + sd).max() for mean, sd in summary.values()))
    bounds = (low - 0.045 * (high - low), high + 0.055 * (high - low))
    ax.set(xlim=bounds, ylim=bounds, aspect="equal")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
              fontsize=10, borderaxespad=0.15, columnspacing=1.2, handlelength=1.9,
              handletextpad=0.5)


def plot(summary, output):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(15, 5.25), layout="constrained")
    for ax, task in zip(fig.subplots(1, 3), TASKS):
        draw(ax, task, summary[task])
    fig.savefig(output / "ls-mtche-pmgda.png", dpi=200, facecolor="white")
    for task in TASKS:
        single = Figure(figsize=(5, 5.25), layout="constrained")
        draw(single.subplots(), task, summary[task])
        single.savefig(output / f"mo-{task.lower()}.png", dpi=240, facecolor="white")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(path):
    result = []
    for method in METHODS:
        for file in sorted((path / method).glob("*.json")):
            record = read_json(file)
            if record["method"] != method:
                raise ValueError(f"Wrong method directory for {file}")
            result.append(record)
    return result


def read_records(root, name):
    rows = read_json(root / f"{name}.json")
    histories = {}
    for row in rows:
        if row["method"] == "ls":
            continue
        key = history_file(row)
        if key not in histories:
            histories[key] = read_json(root / "decisions" / key)
        row.update(histories[key][f'{name}-{row["ray"]}-{row["seed"]}'])
    return rows


def history_file(row):
    return f'{NAMES[row["environment"]].lower()}-{row["method"]}.json'


def save(output, validation, base, final):
    output.mkdir(exist_ok=True, parents=True)
    (output / "decisions").mkdir(exist_ok=True)
    histories = {}
    for name, records in (("initial", base), ("returns", final)):
        public = []
        for row in records:
            public.append({k: v for k, v in row.items() if k not in TRACE})
            if row["method"] != "ls":
                group = histories.setdefault(history_file(row), {})
                group[f'{name}-{row["ray"]}-{row["seed"]}'] = {k: row[k] for k in TRACE if k in row}
        dump(output / f"{name}.json", public)
    for filename, obj in histories.items():
        dump(output / "decisions" / filename, obj)
    dump(output / "validation.json", validation)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=1 if path.parent.name != "decisions" else None,
                               allow_nan=False, separators=(",", ":")) + "\n",
                    encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Root containing validation.json, initial/ and continued/")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    validation = read_json((args.runs or ROOT) / "validation.json")
    sigma, scores = select(validation["validation"])
    if sigma != validation["sigma"]:
        raise ValueError("Incorrect shared sigma")
    for s in CANDIDATES:
        if not np.allclose(scores[s], validation["scores"][str(s)], atol=1e-10, rtol=0):
            raise ValueError("Incorrect validation score")
    if args.runs:
        base, final = collect(args.runs / "initial"), collect(args.runs / "continued")
    else:
        base, final = read_records(ROOT, "initial"), read_records(ROOT, "returns")
    summarize(base, sigma, continued=False)
    summary = summarize(final, sigma)
    template = (ROOT / "README.md").read_text(encoding="utf-8")
    before, rest = template.split(START)
    _, after = rest.split(END)
    save(args.output, validation, base, final)
    plot(summary, args.output)
    (args.output / "README.md").write_text(
        before + table(summary, sigma, scores) + after, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
