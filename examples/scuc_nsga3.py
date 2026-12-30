"""Run NSGA-III on a power-system benchmark and retain the entire search archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from libmoon.problem.scuc import SCUC_PROBLEMS, UC_PROBLEMS
from libmoon.solver.moea import solve_moea
from libmoon.util import get_problem


def evaluate(job):
    name, folder, x = job
    if name in UC_PROBLEMS:
        p = get_problem(name, data_dir=folder, gap=0.001 if name == "SCUC-UCJL30" else 0.01)
        z = p.solve(x, allow_incumbent=True)
        gap, limited = z["mip_gap"], z["status"] == "time_limit"
    else:
        p = get_problem(name)
        z = p.solve(x)
        gap, limited = z["gap"], z["status"] == 1
    if not z["feasible"]:
        raise RuntimeError("Unverified UC result")
    checks = z["residuals"] if "residuals" in z else z["violations"]
    return {"x": x.tolist(), "objectives": [float(z[k]) for k in p.objective_names],
            "gap": float(gap), "time_limit": bool(limited),
            "max_residual": float(max(checks.values()))}


class Batch:
    def __init__(self, problem, pool, folder, paired=None):
        self.problem_name = problem.problem_name
        self.n_var, self.n_obj = problem.n_var, 2
        self.lbound, self.ubound = problem.lbound, problem.ubound
        self.pool, self.folder, self.paired = pool, folder, paired
        self.records = []

    def evaluate(self, x):
        if not self.records and self.paired is not None:
            # Share the *same schedules* for the aligned constant-price baseline.
            # Validate all 36 hourly prices before changing the policy encoding.
            source = get_problem("SCUC-GMLC-3D")
            target = get_problem("SCUC-GMLC-36D")
            for original, policy in zip(self.paired, x, strict=True):
                if (not np.array_equal(source.prices(original["x"]), target.prices(policy))
                        or not 0 <= original["max_residual"] <= 1e-4):
                    raise ValueError("Invalid paired initial schedule")
                self.records.append({**original, "x": policy.tolist()})
            print(self.problem_name, "paired initial schedules", len(self.records), flush=True)
            return np.array([r["objectives"] for r in self.records])
        jobs = [(self.problem_name, self.folder, row) for row in x]
        rows = list(self.pool.map(evaluate, jobs))
        self.records.extend(rows)
        print(self.problem_name, "evaluations", len(self.records),
              "limited", sum(r["time_limit"] for r in rows), flush=True)
        return np.asarray([r["objectives"] for r in rows])


def run(name, pool, folder=None, seed=7, generations=3, baseline=None):
    p = get_problem(name)
    versions = {k: version(k) for k in ("numpy", "scipy", "pandas")}
    size = 6 if name == "PGLIB-UC-RTS" else 12
    levels = np.linspace(0, 1, size)
    if name.startswith("SCUC-GMLC"):
        levels = np.sqrt(np.array([0, 3, 6, 9, 12, 15, 18, 22, 28, 40, 60, 100]) / 100)
    initial = np.repeat(levels[:, None], p.n_var, axis=1)
    if name.endswith("SPEED"):
        initial[:, -1] = levels[::-1]
    paired = None
    if baseline is not None:
        report = json.loads(baseline.read_text(encoding="utf8"))
        if (name != "SCUC-GMLC-36D" or report["problem"] != "SCUC-GMLC-3D"
                or report["method"] != "nsga3" or report["backend"] != "libmoon"
                or report["versions"] != versions or report["population"] != size
                or report["seed"] != seed or tuple(report["objectives"]) != p.objective_names):
            raise ValueError("Incompatible 3D baseline. Use a fresh output directory.")
        paired = report["evaluations"][:size]
    batch = Batch(p, pool, folder, paired)
    result = solve_moea(batch, "nsga3", backend="libmoon", population_size=size,
                        budget=size * generations, initial_design=initial, seed=seed,
                        reference=[6_000_000, 150_000])
    return dict(problem=name, method=result["method"], backend=result["backend"], seed=seed,
                population=size, generations=generations, objectives=p.objective_names,
                versions=versions, paired_initial=0 if paired is None else len(paired),
                front=result["y"].tolist(), evaluations=batch.records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=[*SCUC_PROBLEMS, *UC_PROBLEMS], required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True,
                        help="Use the same folder for 3D then 36D to share initial schedules")
    args = parser.parse_args()
    if args.problem.endswith("SPEED") and args.workers != 1:
        parser.error("Use a single worker for the timed benchmark")
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out / (args.problem + ".json")
    if dest.exists():
        parser.error(f"Output already exists: {dest.name}")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        source = args.out / "SCUC-GMLC-3D.json"
        paired = source if args.problem == "SCUC-GMLC-36D" and source.is_file() else None
        report = run(args.problem, pool, args.data_dir, baseline=paired)
    with dest.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("front", len(report["front"]), flush=True)


if __name__ == "__main__":
    main()
