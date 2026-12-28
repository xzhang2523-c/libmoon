"""Learn two conflicting regression targets, then select a trade-off at inference."""

import torch
from torch import nn

from libmoon.solver.psl import PaLoRA, palora_preferences


def main():
    torch.manual_seed(4)
    x = torch.linspace(-1, 1, 64).view(-1, 1)
    targets = torch.cat((x, -x), dim=1)
    model = PaLoRA(nn.Linear(1, 1, bias=False), n_tasks=2, rank=1)
    optimizer = torch.optim.Adam(model.parameter_groups(lr=0.02))

    def task_losses(prediction, target):
        return (prediction - target).square().mean(dim=0)

    for step in range(201):
        rays = palora_preferences(2, divisions=4, progress=step / 200)
        optimizer.zero_grad()
        model.training_loss(x, targets, task_losses, rays).backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        for ray in palora_preferences(2, divisions=4, progress=1.0, epsilon=0):
            losses = task_losses(model(x, ray), targets)
            print("Preference", ray.tolist(), "task losses", losses.numpy().round(4))


if __name__ == "__main__":
    main()
