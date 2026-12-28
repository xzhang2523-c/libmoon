"""MOSEL single-pass representation and preference alignment training."""

import math

import torch
from torch import nn


class MOSEL(nn.Module):
    """Train a representation and a slower alignment network with one backward.

    alignment takes (features, preference). loss_fn takes (prediction, targets)
    and returns one scalar loss per task. The default scalarization is linear.
    """

    def __init__(self, representation, alignment, n_tasks, *, alpha=1.0):
        super().__init__()
        if type(n_tasks) is not int or n_tasks < 2 or not 0 < alpha < math.inf:
            raise ValueError("Expected at least two tasks and positive Dirichlet concentration")
        if set(representation.parameters()) & set(alignment.parameters()):
            raise ValueError("The two parameter groups must be disjoint")
        self.representation = representation
        self.alignment = alignment
        self.register_buffer("concentration", torch.full((n_tasks,), float(alpha)))

    def parameter_groups(self, lr=1e-3, alignment_lr=1e-4):
        if not 0 < alignment_lr < lr < math.inf:
            raise ValueError("Require 0 < alignment_lr < lr")
        return [{"params": list(self.representation.parameters()), "lr": lr},
                {"params": list(self.alignment.parameters()), "lr": alignment_lr}]

    def forward(self, x, preference):
        r = torch.as_tensor(preference, device=x.device, dtype=x.dtype)
        if (r.shape != self.concentration.shape or not torch.isfinite(r).all()
                or (r < 0).any() or not torch.isclose(r.sum(), r.new_tensor(1.0))):
            raise ValueError("Expected one simplex preference vector")
        return self.alignment(self.representation(x), r)

    def training_loss(self, x, targets, loss_fn, *, preference=None, scalarize=None):
        if preference is None:
            preference = torch.distributions.Dirichlet(self.concentration.to(x)).sample()
        r = torch.as_tensor(preference, device=x.device, dtype=x.dtype)
        losses = loss_fn(self(x, r), targets)
        if losses.shape != r.shape or not torch.isfinite(losses).all():
            raise ValueError("Expected one finite scalar loss per task")
        return losses @ r if scalarize is None else scalarize(losses, r)
