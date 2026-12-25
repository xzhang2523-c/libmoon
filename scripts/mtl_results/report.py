"""Validate paired runs and regenerate the MTL tables from aggregate counts."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from . import BATCH, EPOCHS, IMAGE_METHODS, IMAGES, LR, SEEDS, SIZES, SOURCES, TABLE_METHODS

ROOT = Path(__file__).resolve().parents[2] / "results" / "mtl"
NAMES = {"mnist": "MultiMNIST", "fashion": "Multi-Fashion-MNIST",
         "credit": "Credit", "adult": "Adult", "compas": "COMPAS"}
METHODS = {"ls": "LS", "mgda": "MGDA", "pcgrad": "PCGrad",
           "bce": "BCE", "dp_0.25": "LS (0.25)", "dp_1": "LS (1)"}
IMAGE_COLUMNS = ("Left ↑", "Right ↑", "Mean ↑", "Both ↑")
FAIR_COLUMNS = ("Accuracy ↑", "DP ↓", "TPR gap ↓", "FPR gap ↓", "EOdds ↓", "BCE ↓")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def counts(mapping, keys):
    require(set(mapping) == set(keys) and all(type(n) is int and n >= 0 for n in mapping.values()),
            "Expected nonnegative integer counts")
    return [mapping[k] for k in keys]


def image_scores(row, n):
    left, right, both = counts(row["correct"], ("left", "right", "both"))
    require(both <= min(left, right) and left + right - both <= n, "Impossible joint count")
    return [100 * v / n for v in (left, right, (left + right) / 2, both)]


def fair_scores(row, n):
    """Compute absolute gaps per seed before averaging over seeds."""
    groups = row["groups"]
    require(set(groups) == {"0", "1"}, "Missing group")
    rates = []
    total = correct = 0
    for group in ("0", "1"):
        tp, fp, tn, fn = counts(groups[group], ("tp", "fp", "tn", "fn"))
        size = tp + fp + tn + fn
        require(tp + fn > 0 and tn + fp > 0, "Undefined conditional rate")
        rates.append(((tp + fp) / size, tp / (tp + fn), fp / (fp + tn)))
        correct += tp + tn
        total += size
    require(total == n and math.isfinite(row["bce"]) and row["bce"] >= 0, "Invalid test totals")
    dp, tpr, fpr = [100 * abs(a - b) for a, b in zip(*rates, strict=True)]
    return [100 * correct / n, dp, tpr, fpr, max(tpr, fpr), row["bce"]]


def summarize(data):
    task = data["task"]
    image = task in IMAGES
    methods = IMAGE_METHODS if image else TABLE_METHODS
    epochs = EPOCHS["image" if image else "tabular"]
    train, test = SIZES[task]
    require((data["train"], data["test"]) == (train, test) and data["sha256"] == SOURCES[task][1],
            f"{task} data mismatch")
    require((data["epochs"], data["batch_size"], data["learning_rate"]) == (epochs, BATCH, LR),
            f"{task} training settings changed")
    runs = {(r["method"], r["seed"]): r for r in data["runs"]}
    require(len(runs) == len(data["runs"]) and set(runs) == {(m, s) for m in methods for s in SEEDS},
            f"{task} duplicate or missing run")
    group_totals = set()
    for row in runs.values():
        require(row["updates"] == math.ceil(train / BATCH) * epochs, f"{task} incomplete run")
        if not image:
            group_totals.add(tuple((g["tp"] + g["fn"], g["tn"] + g["fp"])
                                   for g in (row["groups"]["0"], row["groups"]["1"])))
    require(len(group_totals) <= 1, f"{task} group or class totals differ across runs")
    score = image_scores if image else fair_scores
    stats = {}
    for method in methods:
        rows = [score(runs[method, s], test) for s in SEEDS]
        stats[method] = [(mean(col), stdev(col)) for col in zip(*rows, strict=True)]
    return stats


def read_results(directory):
    summary = {}
    for task in SOURCES:
        data = json.loads((directory / f"{task}.json").read_text(encoding="utf-8"))
        require(data["task"] == task, "Task does not match filename")
        summary[task] = summarize(data)
    return summary


def table(summary, image):
    columns = IMAGE_COLUMNS if image else FAIR_COLUMNS
    lines = ["| Dataset | Method | " + " | ".join(columns) + " |", "|---|---|" + "---:|" * len(columns)]
    for task, methods in summary.items():
        if (task in IMAGES) != image:
            continue
        for method, scores in methods.items():
            cells = []
            for name, (avg, sd) in zip(columns, scores, strict=True):
                digits = 3 if name == "BCE ↓" else 2
                cells.append(f"{avg:.{digits}f} ± {sd:.{digits}f}")
            lines.append(f"| [{NAMES[task]}]({task}.json) | {METHODS[method]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render(text, summary):
    for section, image in (("image", True), ("fairness", False)):
        start, end = f"<!-- {section} -->", f"<!-- /{section} -->"
        require(text.count(start) == text.count(end) == 1, f"Missing {section} markers")
        before, tail = text.split(start)
        _, after = tail.split(end)
        text = f"{before}{start}\n\n{table(summary, image)}\n\n{end}{after}"
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--write", action="store_true", help="Update tables and figure in the input directory")
    args = parser.parse_args()
    summary = read_results(args.input)
    # The bundled CPU report shares its directory with the main MTL report.
    path = args.input / ("CPU_BASELINES.md" if args.input.resolve() == ROOT else "README.md")
    if args.write:
        from .plot import plot
        if path.exists():
            text = path.read_text(encoding="utf-8")
        else:
            text = ("# MTL test results\n\nMean ± sample SD over three seeds. Accuracy in %, gaps in points.\n\n"
                    "![Overview](overview.png)\n\n## Two-label image classification\n\n"
                    "<!-- image --><!-- /image -->\n\n## Fairness classification\n\n"
                    "<!-- fairness --><!-- /fairness -->\n")
        path.write_text(render(text, summary), encoding="utf-8", newline="\n")
        plot(summary, args.input / "overview.png")
    else:
        text = path.read_text(encoding="utf-8")
        require(render(text, summary) == text, "Stale MTL tables. Regenerate with --write.")
    print(f"Verified {len(summary)} datasets and {sum(map(len, summary.values())) * len(SEEDS)} runs")


if __name__ == "__main__":
    main()
