"""Compare five bilevel solvers and sweep two weighted Chebyshev methods."""

import torch

from libmoon.solver.bilevel import (
    FORUMSolver, MOMLSolver, MORBiTSolver, WCMHGDSolver, WCPenaltySolver,
)


def lower(x, y):
    return 0.5 * (y - x).square().sum()


def upper(x, y):
    return torch.stack(((y - 1).square().sum(), (y - 2).square().sum()))


def quartic_lower(x, y):
    """Zhang et al. (ICML 2026), Appendix G (iii). Convex in y with zero curvature at y3=0."""
    return 0.5 * (y[:2] - x).square().sum() + y[2] ** 4 / 4


def quartic_upper(x, y):
    return upper(x, y[:1]) + (y[1] - x[0]).square() + y[2].square()


def main():
    x = torch.tensor([0.5], dtype=torch.double)
    y = torch.zeros_like(x)
    w = torch.linspace(0.1, 0.9, 5, dtype=x.dtype)
    prefs = torch.stack((w, 1 - w), dim=1)

    for solver in (MOMLSolver(lower, upper, inner_lr=1., inner_steps=1, step_size=0.1),
                   MORBiTSolver(lower, upper, n_epoch=200, inner_lr=1., step_size=0.1),
                   FORUMSolver(lower, upper, inner_lr=1., inner_steps=1, step_size=0.1)):
        result = solver.solve(x, y)
        print(type(solver).__name__, "objectives", result["objectives"].tolist(),
              "lower residual", result["residual"].item())

    # For both examples the exact PS has 1 <= x <= 2. At the lower optimum,
    # F = ((x-1)^2, (x-2)^2). The exact WC solution equalizes the weighted losses.
    roots = prefs.sqrt()
    exact = (roots[:, 0] + 2 * roots[:, 1]) / roots.sum(1)
    for solver, start in (
        (WCMHGDSolver(lower, upper, inner_steps=1, inner_lr=1., u=4., step_size=0.2), y),
        (WCPenaltySolver(quartic_lower, quartic_upper, n_epoch=1200, step_size=0.008,
                         u=10., v=40.), x.new_tensor([1.5, 1.5, 0.1])),
    ):
        out = solver.solve(x.new_tensor([1.5]), start, prefs)
        print(type(solver).__name__, "columns: r1, x, exact x, F1, F2, lower residual")
        print(torch.column_stack((w, out["x"], exact, out["objectives"], out["residual"])))


if __name__ == "__main__":
    main()
