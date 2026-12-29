"""Run LibMOON NSGA-II on SCUC. Install the value-only-ea and scuc extras."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

from libmoon.problem.scuc import SCUC_PROBLEMS
from libmoon.solver.moea import solve_moea
from libmoon.util import get_problem


def evaluate_policy(job):
    name, index, x = job
    problem = get_problem(name)
    schedule = problem.solve(x)
    record = {
        "id": index,
        "x": x.tolist(),
        "objectives": [float(schedule[k]) for k in problem.objective_names],
        "gap": float(schedule["gap"]),
        "status": int(schedule["status"]),
        "max_residual": max(schedule["residuals" if problem.is_gmlc else "violations"].values()),
    }
    print(name, index, record["objectives"], flush=True)
    return record


class Batch:
    """Evaluate each LibMOON proposal on a fresh model, preserving row order."""

    def __init__(self, problem, pool):
        self.problem_name = problem.problem_name
        self.n_var, self.n_obj = problem.n_var, problem.n_obj
        self.lbound, self.ubound = problem.lbound, problem.ubound
        self.records = []
        self.pool = pool

    def evaluate(self, x):
        jobs = [(self.problem_name, i, row) for i, row in enumerate(x, len(self.records))]
        batch = list(self.pool.map(evaluate_policy, jobs))
        self.records.extend(batch)
        return np.array([r["objectives"] for r in batch])


def run(name, pool, gens, seed):
    p = get_problem(name)
    batch = Batch(p, pool)
    initial = None
    if p.is_gmlc:
        prices = np.array([0, 3, 6, 9, 12, 15, 18, 22, 28, 40, 60, 100])
        initial = np.repeat(np.sqrt(prices[:, None] / 100), p.n_var, axis=1)
    size = 12 if p.is_gmlc else 8
    result = solve_moea(
        batch,
        "nsga2",
        budget=size * gens,
        population_size=size,
        seed=seed,
        reference=[5e6, 120000] if p.is_gmlc else [5e5, 60 if p.speed else 8000],
        initial_design=initial,
    )
    report = {
        "problem": name,
        "solver": "libmoon.solver.moea.solve_moea",
        "method": result["method"],
        "seed": seed,
        "population": size,
        "versions": {k: version(k) for k in ("numpy", "scipy", "pymoo", "pandas")},
        "objectives": p.objective_names,
        "reference": result["reference"].tolist(),
        "hypervolume": result["hypervolume"],
        "front": result["y"].tolist(),
        "evaluations": batch.records,
    }
    print(name, "front size", len(report["front"]), "HV", report["hypervolume"])
    print("  ".join(p.objective_names))
    for first, second in sorted(report["front"]):
        print(f"{first:,.2f}  {second:,.3f}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", choices=[*SCUC_PROBLEMS, "both"], default="both")
    parser.add_argument("--gens", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("scuc-run"))
    args = parser.parse_args()
    names = ["SCUC-GMLC-3D", "SCUC-GMLC-36D"] if args.problem == "both" else [args.problem]
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for name in names:
            path = args.out / (name + ".json")
            if path.exists():
                raise FileExistsError(path)
            report = run(name, pool, args.gens, args.seed)
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
