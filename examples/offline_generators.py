"""Compare two continuous generators using only a fixed table of observations."""

import torch
from libmoon.solver.offline import PCD, ParetoFlow


def main():
    x = torch.linspace(-1, 1, 128)[:, None]
    y = torch.cat(((x - 1).square(), (x + 1).square()), 1)
    for method in (PCD, ParetoFlow):
        model = method(hidden=32, seed=17).fit(x, y, steps=200)
        designs = model.sample(6, steps=16)
        print(method.__name__, designs.flatten().tolist())


if __name__ == "__main__":
    main()
