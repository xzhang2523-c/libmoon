"""Run a small SVH-PSL experiment with an exact oracle budget (mobo extra)."""

import argparse

import numpy as np
from scipy.stats import qmc

from libmoon.solver.psl import SVHPSLSolver
from libmoon.util import get_problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Use 20 batches of 5 after 20 initial points")
    full = parser.parse_args().full
    problem = get_problem("VLMOP2", n_var=2)
    unit = qmc.LatinHypercube(problem.n_var, seed=3).random(20)
    solver = SVHPSLSolver(
        problem,
        unit,
        MAX_FE=120 if full else 30,
        BATCH_SIZE=5,
        n_steps=300 if full else 60,
        n_candidate=200 if full else 80,
        n_pref_update=10,
        seed=3,
        ref_point=[1.0, 1.0],
    )
    result = solver.solve()
    print("HV by evaluation count", result["hv"])
    weights = np.linspace(0.05, 0.95, 8)
    x = solver.predict(np.column_stack((weights, 1 - weights)))
    print("Predicted designs, without additional evaluations")
    print(x.round(5))


if __name__ == "__main__":
    main()
