"""Run paired bounded BO methods on the same Latin hypercubes as LibMOON Figure 7."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import os
from pathlib import Path

import numpy as np
import torch

from libmoon.solver.mobo.unified_workflow import run_mobo
from libmoon.solver.mobo.utils.lhs import lhs
from .problems import comparison_problem
from .protocol import BATCH, BUDGET, PAPER_REF, PROBLEMS, SEEDS, checkpoints, stem

METHOD = "MOBO-OSD"
ADDITIONS = ("STAGE-BO", "MOCOBO")
SOLVERS = {METHOD: "mobo_osd", "STAGE-BO": "stage_bo", "MOCOBO": "mocobo", "JES": "jes"}


def run_job(job):
    root, name, seed, method = job
    problem = comparison_problem(name, PROBLEMS[name])
    tag = stem(name, method, seed)
    directory = root / tag
    np.random.seed(seed)
    design = lhs(problem.n_var, samples=checkpoints(name)[0])

    def evaluate(x):
        return problem.evaluate(torch.from_numpy(x)).numpy()

    # The full-covariance JES bound produced nonfinite initialization weights
    # on RE21. Use BoTorch's diagonal bound consistently across all four tasks.
    options = {"estimation_type": "LB2"} if method == "JES" else None
    run_mobo(evaluate, method=SOLVERS[method], identity="figure7-" + name,
             output=directory, bounds=[problem.lbound, problem.ubound], n_obj=2,
             reference=PAPER_REF, seed=seed, budget=BUDGET, batch=BATCH, initial_design=design,
             solver_options=options)
    stats = json.loads((directory / "result.json").read_text(encoding="utf8"))
    if stats["completed"] != BUDGET or list(map(int, stats["hv"])) != checkpoints(name):
        raise ValueError(f"Incomplete run {tag}")
    batch_key = "osd_batches" if method == METHOD else SOLVERS[method] + "_batches"
    meta = dict(problem=name, method=method, seed=seed, dimension=problem.n_var,
                budget=BUDGET, batch=BATCH, initial=len(design), reference=PAPER_REF,
                options=stats["solver_options"], diagnostics=stats[batch_key])
    if "cover" in stats:
        meta["cover"] = stats["cover"]
    with np.load(directory / "observations.npz") as data:
        np.savez_compressed(root / (tag + ".npz"), x=data["x"], y=data["y"],
                            fe=checkpoints(name), hv=list(stats["hv"].values()),
                            metadata=json.dumps(meta))
    print(tag, stats["hv"][str(BUDGET)], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--problems", choices=PROBLEMS, nargs="+", default=list(PROBLEMS))
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    parser.add_argument("--methods", choices=SOLVERS, nargs="+", default=[METHOD])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_job, product([args.output], args.problems, args.seeds, args.methods)))


if __name__ == "__main__":
    main()
