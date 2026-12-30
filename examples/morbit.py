"""Three independent lower responses and one shared robust decision."""

import torch

from libmoon.solver.bilevel import MORBiTSolver


def response(x):
    return torch.cat((x, 2 * x, -x))


def lower(x, y):
    return 0.5 * (y - response(x)).square().sum()


def upper(x, y):
    return (y - y.new_tensor([0., 3., -0.5])).square()


def main():
    # At the exact lower response, the losses are x², (2x-3)² and (x-0.5)².
    # Their mean is minimized at 13/12. The first two tie at the minimax x=1.
    x = torch.tensor([0.25], dtype=torch.float64)
    solver = MORBiTSolver(lower, upper, n_epoch=240, inner_lr=1., step_size=0.05,
                          dual_lr=0.05, project_x=lambda z: z.clamp(0., 2.))
    out = solver.solve(x, x.new_zeros(3))
    mean_x = x.new_tensor([13 / 12])
    print("Mean optimum    x = 13/12, worst loss =", upper(mean_x, response(mean_x)).max().item())
    print("MORBiT          x =", out["x"].item(), "worst loss =", out["worst_loss"].item())
    print("Task losses", out["objectives"].tolist())
    print("Dual weights", out["weights"].tolist())
    print("Lower residual", out["residual"].item())


if __name__ == "__main__":
    main()
