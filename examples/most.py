"""Find eight solutions on VLMOP1 with the few-objective extension of MosT."""

import torch

from libmoon.solver.gradient import MosTSolver
from libmoon.util import get_problem


def main():
    problem = get_problem("VLMOP1", n_var=2)
    start = (
        torch.rand(8, 2, generator=torch.Generator().manual_seed(13), dtype=torch.double) * 2 - 1
    )
    solver = MosTSolver(problem, step_size=0.01, n_epoch=200, seed=13, hv_ref=[1.2, 1.2])
    result = solver.solve(start)
    print("Final minimization objectives")
    print(result["y"].round(5))


if __name__ == "__main__":
    main()
