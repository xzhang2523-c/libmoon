"""Run the Figure 7 comparison with the inherited LibMOON acquisition solvers."""

import argparse
import contextlib
import itertools
import json
import os
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning

from libmoon.solver.mobo.methods.dirhvego_solver import DirHVEGOSolver
from libmoon.solver.mobo.methods.psldirhvei_solver import PSLDirHVEISolver
from libmoon.solver.mobo.utils.lhs import lhs
from scripts.mobo_comparison.problems import comparison_problem

from .protocol import (
    ALL_METHODS,
    BATCH,
    BUDGET,
    METHODS,
    PAPER_REF,
    PROBLEMS,
    SEEDS,
    UPSTREAM,
    checkpoints,
    stem,
)


def solver_class(method):
    if method == METHODS[0]:
        return DirHVEGOSolver
    if method == METHODS[1]:
        return PSLDirHVEISolver
    if method == METHODS[2]:
        from .greedy import PlanarPSLMOBO

        return PlanarPSLMOBO
    if method == UPSTREAM:
        from .historical import UpstreamUpdate

        return UpstreamUpdate
    raise ValueError(method)


def run_one(job):
    name, method, seed, dest = job
    torch.set_num_threads(1)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    problem = comparison_problem(name, n_var=PROBLEMS[name])
    design = lhs(problem.n_var, samples=checkpoints(name)[0])
    solver = solver_class(method)(problem, design, BUDGET, BATCH, ref_point=PAPER_REF)
    tag = stem(name, method, seed)
    print(f"Start {tag}", flush=True)
    start = time.monotonic()
    with (
        (dest / f"{tag}.log").open("w", buffering=1) as log,
        contextlib.redirect_stderr(log),
        contextlib.redirect_stdout(log),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", ConvergenceWarning)
        result = solver.solve()
        for warning in caught:
            print(warning.category.__name__, warning.message)
    if list(result["hv"]) != checkpoints(name) or len(result["x"]) != BUDGET:
        raise RuntimeError(f"Incomplete evaluation history for {tag}")
    if not np.isfinite(result["y"]).all():
        raise ValueError(f"Invalid objectives for {tag}")
    packages = ("torch", "numpy", "scipy", "scikit-learn", "pymoo", "botorch")
    metadata = dict(
        problem=name,
        method=method,
        seed=seed,
        dimension=problem.n_var,
        budget=BUDGET,
        batch=BATCH,
        initial=len(design),
        reference=PAPER_REF,
        python=sys.version.split()[0],
        versions={k: version(k) for k in packages},
        gp_warnings=sum(issubclass(w.category, ConvergenceWarning) for w in caught),
        gp_fit_warnings=sum("failed to converge" in str(w.message) for w in caught),
    )
    pending = dest / f"{tag}.partial"
    with pending.open("wb") as out:
        np.savez_compressed(
            out,
            x=result["x"],
            y=result["y"],
            fe=list(result["hv"]),
            hv=list(result["hv"].values()),
            metadata=json.dumps(metadata),
        )
    pending.replace(dest / f"{tag}.npz")
    print(
        f"Done {tag} HV {result['hv'][BUDGET]:.6f} in {time.monotonic() - start:.1f}s", flush=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--problems", choices=PROBLEMS, nargs="+", default=list(PROBLEMS))
    p.add_argument("--methods", choices=ALL_METHODS, nargs="+", default=ALL_METHODS)
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    jobs = [(n, m, s, a.output) for n, m, s in itertools.product(a.problems, a.methods, a.seeds)]
    if len(set(jobs)) != len(jobs):
        p.error("Duplicate jobs are not allowed")
    for name, method, seed, dest in jobs:
        if (dest / f"{stem(name, method, seed)}.npz").exists():
            p.error("Run already exists. Select missing jobs or use a fresh directory.")
    if a.workers == 1:
        for job in jobs:
            run_one(job)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(run_one, jobs))


if __name__ == "__main__":
    main()
