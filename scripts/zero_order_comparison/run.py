"""Run the paired, value-only benchmark. No objective derivatives are used."""

import argparse
import json
import platform
from itertools import product
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.stats import qmc

from libmoon.solver.zeroth_order import VectorValueOracle, ZerothOrderMOO
from scripts.mobo_comparison.problems import comparison_problem
from scripts.mobo_comparison.protocol import PROBLEMS, SEEDS

METHODS = ("ES-LS", "ES-MGDA", "Sobol")
JOBS = tuple(product(PROBLEMS, METHODS, SEEDS))
STARTS = 8
DIRECTIONS = 8
ROUNDS = 40
SIGMA = 0.05
STEP_SIZE = 0.08
BLOCK = 2 * DIRECTIONS + 1
FE = STARTS * (1 + np.arange(ROUNDS + 1) * BLOCK)
BUDGET = int(FE[-1])
WEIGHTS = np.linspace(0.01, 0.99, STARTS)
PROTOCOL = dict(
    starts=STARTS,
    rounds=ROUNDS,
    directions=DIRECTIONS,
    sigma=SIGMA,
    step_size=STEP_SIZE,
    first_weights=WEIGHTS.tolist(),
    budget=BUDGET,
)


def design(dim, seed, count):
    """Use prefixes of the same scrambled net for all three methods."""
    return qmc.Sobol(dim, scramble=True, seed=seed).random_base2((count - 1).bit_length())[:count]


def physical(problem, u):
    """Extend the objective to every probe by projecting onto the unit box."""
    return problem.lbound + (problem.ubound - problem.lbound) * np.clip(u, 0.0, 1.0)


def run_one(name, method, seed, rounds=ROUNDS):
    if method not in METHODS or not 1 <= rounds <= ROUNDS:
        raise ValueError("Unknown method or invalid round count")
    dim = PROBLEMS[name]
    problem = comparison_problem(name, n_var=dim)
    budget = int(FE[rounds])
    if method == "Sobol":
        x = physical(problem, design(dim, seed, budget))
        return x, problem.evaluate(x)

    # Log in query order, including repeated calls and both sides of each probe.
    x = np.empty((budget, dim))
    y = np.empty((budget, 2))
    cursor = 0

    def evaluate(u):
        nonlocal cursor
        design_point = physical(problem, u)
        values = problem.evaluate(design_point)
        x[cursor], y[cursor] = design_point[0], values[0]
        cursor += 1
        return values

    oracle = VectorValueOracle(evaluate, dim, 2, name, budget)
    solvers = []
    for i, point in enumerate(design(dim, seed, STARTS)):
        w = WEIGHTS[i]
        solvers.append(
            ZerothOrderMOO(
                oracle,
                point,
                seed=STARTS * seed + i,
                directions=DIRECTIONS,
                sigma=SIGMA,
                step_size=STEP_SIZE,
                bounds=(np.zeros(dim), np.ones(dim)),
                method="ls" if method == "ES-LS" else "mgda",
                weights=(w, 1 - w) if method == "ES-LS" else None,
            )
        )
    for _ in range(rounds):
        for solver in solvers:
            if not solver.step():
                raise RuntimeError("Query budget exhausted before completing the round")
    if (
        cursor != budget
        or oracle.queries != budget
        or oracle.reporting_queries != STARTS * (1 + rounds)
    ):
        raise RuntimeError("Incorrect number of probes or reporting calls")
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    versions = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch=str(torch.__version__),
    )
    print(versions, flush=True)
    arrays = {"metadata": json.dumps(dict(protocol=PROTOCOL, versions=versions))}
    for name, method, seed in JOBS:
        key = f"{name}_{method}_{seed}"
        arrays[key + "_x"], arrays[key + "_y"] = run_one(name, method, seed)
        print(key, BUDGET, flush=True)
    args.archive.parent.mkdir(exist_ok=True, parents=True)
    with args.archive.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    main()
