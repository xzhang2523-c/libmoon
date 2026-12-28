"""Compare the first and final SURF rounds on the convex VLMOP1 front."""

import numpy as np
import torch

from libmoon.solver.gradient import SURFSolver
from libmoon.util import get_problem


def main():
    problem = get_problem("VLMOP1", n_var=2)
    initial = torch.zeros((11, 2), dtype=torch.float64)
    result = SURFSolver(problem, n_rounds=10, n_epoch=120, step_size=0.04).solve(initial)
    for label, y in zip(("First", "Last"), result["y_history"][[0, -1]]):
        gaps = np.linalg.norm(np.diff(y, axis=0), axis=1)
        print(f"{label} round, gap SD / mean = {gaps.std() / gaps.mean():.5f}")
    print("Final weights and objective pairs")
    print(np.column_stack((result["weights"], result["y"])).round(5))


if __name__ == "__main__":
    main()
