"""Reconcile the bundled, aggregate-only evaluation records using the standard library."""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

if __package__:
    from .mtl_results.paper import render_mtl
    from .mtl_results.report import read_results
else:
    # Python -I omits the script directory. Load the adjacent standard-library helpers.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mtl_results.paper import render_mtl
    from mtl_results.report import read_results

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "mtl"
COUNTS = {
    "finite_MOO": (83, 84),
    "engineering_PSL": (34, 36),
    "author": (12, 12),
    "image": (24, 24),
    "MOBO": (96, 96),
    "validation": (18, 18),
    "heldout": (18, 18),
    "MORL": (75, 75),
}
FAILURES = {("finite_MOO", "RE37", "epo", 0),
            ("engineering_PSL", "RE37", "epo", 0),
            ("engineering_PSL", "RE37", "epo", 2)}
GPI = {"MO-HalfCheetah-v2", "MO-Hopper-v3", "MO-Swimmer-v2", "MO-Walker2d-v2"}
COSTS = ("training_interactions", "internal_selection_interactions",
         "original_final_eval_interactions")


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def require(condition, label):
    if not condition:
        raise ValueError(f"Result verification failed for {label}")


def compare(x, y, label):
    require(math.isfinite(x) and math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-12), label)


def key(row):
    return row["family"], row["task"], row["method"]


def verify_groups():
    seeds, groups = load("seeds.json"), load("groups.json")
    sources = load("source_hashes.json")
    data = defaultdict(dict)
    for r in seeds:
        k, s = key(r), r["seed"]
        require(s not in data[k] and r["source"] in sources, (k, s))
        failed = (*k, s) in FAILURES
        require(r["status"] == ("NATIVE_INFEASIBLE" if failed else "PASS"), (k, s))
        require((r["hv"] is None) == failed, (k, s))
        data[k][s] = r["hv"]
        if r["family"] == "MOBO":
            require((r["charged_vectors"], r["initial_vectors"]) == (160, 32), k)
            design = "scrambled Sobol" if r["task"] == "RE35" else "LHS"
            require(r["initial_design"] == design, k)
        if r["family"] == "image":
            require((r["conditions"], r["split"]) == (21, "validation"), k)
        if r["family"] == "author":
            require(r["updates"] == 1000, k)
    require(len(groups) == len(data) == len({key(r) for r in groups}) == 113, "group count")
    require({key(r) for r in groups} == set(data), "group identities")
    planned, passed = Counter(), Counter()
    for g in groups:
        k = key(g)
        f, task, method = k
        expected = range(40, 45) if f == "MOBO" and task in {"RE35", "RE37"} else range(3)
        require(sorted(data[k]) == list(expected), k)
        a = [x for x in data[k].values() if x is not None]
        require((len(a), len(data[k])) == (g["accepted"], g["planned"]), k)
        compare(mean(a), g["hv_mean"], k)
        if len(a) > 1:
            compare(stdev(a), g["hv_sd"], k)
        else:
            require(g["hv_sd"] is None, k)
        planned[f] += len(data[k])
        passed[f] += len(a)
    require({k: (passed[k], planned[k]) for k in planned} == COUNTS, "panel totals")
    def adult(family):
        return {(r["method"], r["seed"], r["fixed_candidates"])
                for r in seeds if r["family"] == family}

    require(adult("heldout") == adult("validation"), "paired Adult views")
    control = [r for r in seeds if r["family"] == "MORL"]
    coverage = Counter(r["task"] for r in control if r["method"] == "gpils")
    require(coverage == {env: 3 for env in GPI}, "GPI-LS coverage")
    for method in ("capql", "morld", "pgmorl"):
        require({r["task"] for r in control if r["method"] == method}
                == {r["task"] for r in control} and len({r["task"] for r in control}) == 7, method)
    walker = [r for r in control if r["method"] == "gpils" and r["task"] == "MO-Walker2d-v2"]
    require(tuple(sum(r[c] for r in walker) for c in COSTS)
            == (600000, 7837381, 155799), "Walker2d original counts")
    return groups, control


def area(points, ref):
    """Area of the union of rectangles between minimization points and ref."""
    right, top = ref
    total = 0.0
    for x, y in sorted(points):
        require(math.isfinite(x) and math.isfinite(y), "non-finite loss")
        if x < right and y < top:
            total += (right - x) * (top - y)
            top = y
    return total


def verify_cifar():
    panel = load("cifar100.json")
    rows, methods = panel["models"], panel["methods"]
    sizes = {"ls": 5, "tche": 5, "pmgda": 5, "mgda": 1, "epo": 5}
    require(panel["reference"] == [3, 3] and len(rows) == 63, "CIFAR-100 panel")
    require(len(methods) == 5 and {r["method"] for r in methods} == set(sizes), "methods")
    for entry in methods:
        method = entry["method"]
        models = [r for r in rows if r["method"] == method]
        n = sizes[method]
        require(entry["points_per_seed"] == n and len(models) == entry["models"] == n * 3, method)
        require(sum(r["retained_updates"] for r in models) == entry["retained_updates"], method)
        hv = []
        for seed in range(3):
            subset = [r for r in models if r["seed"] == seed]
            # The single MGDA model has no preference index.
            indices = [None] if method == "mgda" else list(range(n))
            require(Counter(r["index"] for r in subset) == Counter(indices), (method, seed))
            for r in subset:
                compare(mean(r["test_group_accuracy"]), r["test_macro_accuracy"], (method, seed))
            hv.append(area([r["test_group_CE"] for r in subset], panel["reference"]))
        for x, y in zip(hv, entry["test"], strict=True):
            compare(x, y, method)
        compare(mean(hv), entry["test_mean"], method)
        compare(stdev(hv), entry["test_sd"], method)
        compare(mean(r["test_macro_accuracy"] for r in models), entry["test_macro_accuracy"], method)
    return methods


def verify_queries():
    rows = load("value_only.json")
    expected = {(p, m, s) for p in ("RE21", "RE35", "RE37")
                for m in ("nsga2", "moead", "sobol") for s in range(3)}
    require(len(rows) == 27 and {(r["problem"], r["method"], r["seed"]) for r in rows}
            == expected, "value-only coverage")
    for r in rows:
        require(r["attempted"] == 300 and 0 <= r["duplicates"] <= 300, r)
        require(r["source"] == ("zo35" if r["problem"] == "RE35" else "zo"), r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate results/mtl/README.md")
    args = parser.parse_args()
    # Check the historical data independently of the five-task MTL report.
    verify_groups()
    verify_cifar()
    verify_queries()
    read_results(RESULTS)
    table = render_mtl()
    path = RESULTS / "README.md"
    if args.write:
        path.write_text(table, encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == table, "stale results/mtl/README.md")
    print("PASS 500 MTL test loss pairs, 63 CPU runs, 113 groups, 3 native infeasibilities, 75 MORL paths, "
          "63 CIFAR-100 models and 27 value-only histories")


if __name__ == "__main__":
    main()
