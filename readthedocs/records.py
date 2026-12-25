"""Read existing aggregate and cost records without retraining or resampling."""
from collections import defaultdict
import json


def load(root, name):
    return json.loads((root / f"results/mtl/{name}.json").read_text(encoding="utf8"))


def table(rows):
    lines = ["| Task | Method | Accepted / planned | Mean HV | SD |",
             "| :-- | :-- | --: | --: | --: |"]
    for r in rows:
        count = f"{r['accepted']} / {r['planned']}"
        def number(key):
            return "—" if r[key] is None else format(r[key], ".6g")
        lines.append(f"| {r['task']} | {r['method']} | {count} | {number('hv_mean')} | {number('hv_sd')} |")
    return "\n".join(lines)


LABELS = {
    "finite_MOO": "Finite sets", "engineering_PSL": "Engineering PSL",
    "image": "Image", "author": "Author protocol", "MOBO": "Bayesian optimization",
    "MORL": "Control policies", "validation": "Validation", "heldout": "Heldout",
}


def render_records(root, emit):
    records = defaultdict(list)
    for record in load(root, "groups"):
        records[record["family"]].append(record)
    text = """# Recorded scores and interaction counts

Each row reports the stored mean hypervolume (HV) and standard deviation (SD)
for one task and method. Check the accepted count before comparing scores.
The two accepted RE37 runs for EPO exclude an infeasible run. The Adult
validation and held-out views measure the same searches. Count each search once.

[Study protocols](../docs/EVALUATION_RESULTS.md) · {download}`Aggregate JSON <../../../results/mtl/groups.json>` · {download}`Per-seed JSON <../../../results/mtl/seeds.json>`
"""
    for family, rows in records.items():
        text += f"\n## {LABELS.get(family, family)}\n\n" + table(rows) + "\n"
    text += """
## Grouped CIFAR-100

The known-task evaluation uses the two group losses with reference (3, 3).
[Protocol](../docs/CIFAR100_GROUPED_RESULTS.md) · {download}`Model records <../../../results/mtl/cifar100.json>`

| Method | Models | Points per seed | Mean test HV | SD | Macro accuracy |
| :-- | --: | --: | --: | --: | --: |
"""
    for row in load(root, "cifar100")["methods"]:
        text += ("| {method} | {models} | {points_per_seed} | {test_mean:.5f} | "
                 "{test_sd:.5f} | {test_macro_accuracy:.2%} |\n").format(**row)
    text += """
## GPI-LS interactions summed over three seeds

[Control protocol](../docs/GPI_LS_WORKFLOW.md). Each column counts a distinct stage.

| Environment | Training | Internal selection | Original final evaluation |
| :-- | --: | --: | --: |
"""
    costs = defaultdict(list)
    for row in load(root, "seeds"):
        if row["family"] == "MORL" and row["method"] == "gpils":
            costs[row["task"]].append(row)
    for task, runs in sorted(costs.items()):
        if len(runs) != 3 or len({r["seed"] for r in runs}) != 3:
            raise ValueError(f"Check the GPI-LS seed count for {task}")
        keys = ("training_interactions", "internal_selection_interactions", "original_final_eval_interactions")
        sums = [f"{sum(r[k] for r in runs):,}" for k in keys]
        text += f"| {task} | " + " | ".join(sums) + " |\n"
    emit("results/records", text)
