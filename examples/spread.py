"""Run SPREAD on VLMOP2 and print the nondominated part of its archive."""

import numpy as np

from libmoon.solver.gradient import SPREADSolver
from libmoon.util import get_problem


def main():
    problem = get_problem("VLMOP2", n_var=3)
    x = np.random.default_rng(0).uniform(-1, 1, size=(16, 3))
    result = SPREADSolver(problem, seed=0, hv_ref=[1, 1]).solve(x)
    front = result["nondominated_indices"]
    print("Objective evaluations", result["point_evaluations"])
    print("Nondominated objective pairs")
    print(result["y"][front].round(5))


if __name__ == "__main__":
    main()
