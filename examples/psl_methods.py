"""Short CPU examples for PHN-HVVS, Neural-ES and MOSEL."""

import torch
from torch import nn

from libmoon.solver.psl import MOSEL, NeuralES, phn_hvvs_loss, voronoi_preferences
from libmoon.util import get_problem


class Alignment(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(6, 2)

    def forward(self, features, ray):
        return self.head(torch.cat((features, ray.expand(len(features), -1)), 1))


def main():
    torch.manual_seed(7)
    problem = get_problem("VLMOP1", n_var=4)
    hypernet = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 4), nn.Tanh())
    search = NeuralES(2, 4, block_size=2, lower=-1, upper=1)
    optimizer = torch.optim.Adam([*hypernet.parameters(), *search.parameters()], lr=0.01)
    for step in range(40):
        rays = voronoi_preferences(8, 2, seed=step)
        loss = phn_hvvs_loss(problem.evaluate(hypernet(rays)), rays, [2, 2])
        es = search.evolution_loss(rays, problem.evaluate)
        optimizer.zero_grad()
        (loss + es).backward()
        optimizer.step()
    print("PHN-HVVS and Neural-ES designs", hypernet(rays).shape, search(rays).shape)

    # A finite set of independent designs can use the same HV objective.
    designs = torch.zeros(8, 4, requires_grad=True)
    optimizer = torch.optim.Adam([designs], lr=0.02)
    for _ in range(40):
        optimizer.zero_grad()
        phn_hvvs_loss(problem.evaluate(designs), rays, [2, 2]).backward()
        optimizer.step()
    print("Finite-set objective pairs", problem.evaluate(designs.detach()))

    model = MOSEL(nn.Linear(3, 4), Alignment(), 2)
    optimizer = torch.optim.Adam(model.parameter_groups())
    x = torch.randn(32, 3)
    targets = torch.stack((x[:, 0], x[:, 1]), 1)
    optimizer.zero_grad()
    loss = model.training_loss(x, targets, lambda pred, y: (pred - y).square().mean(0))
    loss.backward()
    optimizer.step()
    print("MOSEL weighted loss", loss.item())


if __name__ == "__main__":
    main()
