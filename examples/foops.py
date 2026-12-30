"""Find VLMOP1 points along three objective rays with independent FOOPS solves."""

import torch

from libmoon.solver.gradient import FOOPSSolver
from libmoon.util import get_problem


def main():
    problem = get_problem("VLMOP1", n_var=2)
    x0 = torch.tensor([[0.6, -0.6]], dtype=torch.double)

    for ray in ((0.2, 0.8), (0.5, 0.5), (0.8, 0.2)):
        def preference(x, ray=ray):
            # Squared distance from F(x) to the line through this ray.
            f1, f2 = problem.evaluate(x[None])[0]
            a, b = ray
            return (b * f1 - a * f2).square() / (a**2 + b**2)

        solver = FOOPSSolver(problem, preference, n_epoch=200, inner_steps=10,
                             alpha=0.2, beta=0.05, tau=0.01,
                             gamma=lambda t: min(0.05 + 0.01 * t, 1.5))
        result = solver.solve(x0)
        f = result["y"][0]
        print("target", ray, "observed", (f / f.sum()).round(4), "F(x)", f.round(4))


if __name__ == "__main__":
    main()
