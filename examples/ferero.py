"""Assign three VLMOP1 designs to different objective rays using FERERO."""

import torch
from libmoon.solver.gradient import FEREROSolver
from libmoon.util import get_problem


def main():
    problem = get_problem("VLMOP1", n_var=2)
    rays = [[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]]
    x = torch.zeros(3, problem.n_var, dtype=torch.double)
    result = FEREROSolver(problem, rays, n_epoch=20, step_size=0.4).solve(x)
    print("Final objective pairs")
    print(result["y"].round(5))


if __name__ == "__main__":
    main()
