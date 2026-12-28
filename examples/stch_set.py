"""Evaluate five decisions per STCH-Set instance, with one loss per objective."""

import torch
from libmoon.util import get_problem
from libmoon.solver.gradient import stch_set_loss


def main():
    generator = torch.Generator().manual_seed(21)
    for name, count in (("quadratic_func", 128), ("quadratic_func", 1024),
                        ("mixed_linear_regression", 1000), ("mixed_nonlinear_regression", 1000)):
        problem = get_problem(name, n_obj=count, seed=7)
        x = torch.randn(5, problem.n_var, generator=generator, requires_grad=True)
        optimizer = torch.optim.Adam([x], lr=0.01)
        for _ in range(50):
            optimizer.zero_grad()
            stch_set_loss(problem(x), mu=0.1).backward()
            optimizer.step()
        with torch.no_grad():
            losses = problem(x)
            worst = losses.amin(dim=0).amax()
            print(name, tuple(losses.shape), "worst covered loss", round(worst.item(), 4))


if __name__ == "__main__":
    main()
