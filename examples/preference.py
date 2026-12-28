"""Optimize an extra decision-space loss on the VLMOP1 Pareto set."""

import torch
from libmoon.solver.gradient import PMMSolver, ParetoM3Solver
from libmoon.util import get_problem


def main():
    problem = get_problem("VLMOP1", n_var=2)
    x = torch.zeros(1, 2, dtype=torch.double)

    def preference(z):
        return (z - 0.25).square().sum()

    for solver in (PMMSolver, ParetoM3Solver):
        result = solver(problem, preference, n_epoch=150).solve(x)
        print(solver.__name__, result["x"], result["y"])


if __name__ == "__main__":
    main()
