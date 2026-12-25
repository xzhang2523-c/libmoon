"""Offline SPREAD using an immutable table of observations."""

import numpy as np

from libmoon.solver.offline import OfflineSPREAD
from libmoon.util import get_problem


def main():
    problem = get_problem("VLMOP2", n_var=3)
    x = np.random.default_rng(0).uniform(-1, 1, size=(512, 3))
    y = problem.evaluate(x)

    # Only the recorded arrays and bounds are available to the optimizer.
    solver = OfflineSPREAD([problem.lbound, problem.ubound], surrogate_steps=3500, seed=0)
    result = solver.fit(x, y).select(16)
    print("True evaluations during training and selection", result["true_evaluations"])
    print("Predicted objective pairs")
    print(result["y_pred"].round(5))

    # Optional independent check, after the entire set has been selected.
    held_out = problem.evaluate(result["x"])
    print("Mean absolute error by objective", np.abs(held_out - result["y_pred"]).mean(0))


if __name__ == "__main__":
    main()
