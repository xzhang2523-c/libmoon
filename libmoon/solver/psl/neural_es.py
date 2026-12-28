"""Neural-ES for black-box Pareto set learning, Lu et al., NeurIPS 2025."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class NeuralES(nn.Module):
    """Autoregressive Gaussian blocks with a rank-one covariance correction.

    forward returns the conditional means. For training call evolution_loss
    with an objective callback and backpropagate its gradient surrogate.
    The callback is invoked once on N * population designs without autograd.
    """

    def __init__(self, n_obj, n_var, *, block_size=1, hidden=64, lower=None, upper=None):
        super().__init__()
        if (any(type(n) is not int or n < 1 for n in (n_obj, n_var, block_size, hidden))
                or n_obj < 2 or n_var % block_size):
            raise ValueError("Need positive sizes, n_obj >= 2 and block_size dividing n_var")
        self.n_obj, self.n_var, self.block_size = n_obj, n_var, block_size
        self.start = nn.Linear(n_obj, hidden)
        self.cell = nn.GRUCell(block_size, hidden)
        self.head = nn.Linear(hidden, 2 * block_size + 1)
        if (lower is None) != (upper is None):
            raise ValueError("Supply both bounds or neither")
        for name, value in (("lower", lower), ("upper", upper)):
            bound = None if value is None else torch.as_tensor(value).to(self.head.weight).expand(n_var).clone()
            self.register_buffer(name, bound)
        if lower is not None and not (torch.isfinite(self.lower).all() and
                                      torch.isfinite(self.upper).all() and (self.lower < self.upper).all()):
            raise ValueError("Require finite ordered bounds")

    def _generate(self, prefs, rng=None, sample=False):
        if (prefs.ndim != 2 or not len(prefs) or prefs.shape[1] != self.n_obj
                or not torch.isfinite(prefs).all() or (prefs < 0).any()
                or not torch.allclose(prefs.sum(1), torch.ones_like(prefs[:, 0]))):
            raise ValueError("Expected simplex preference rows")
        state = self.start(prefs).tanh()
        blocks, terms = [], []
        d = self.block_size
        for _ in range(self.n_var // d):
            mean, v, raw = self.head(state).split((d, d, 1), dim=1)
            sigma = F.softplus(raw) + 1e-6
            if sample:
                with torch.no_grad():
                    z = torch.empty_like(mean).normal_(generator=rng)
                    r = torch.empty_like(sigma).normal_(generator=rng)
                    delta = sigma * (z + r * v)
                    block = mean + delta
                    # Eq. 11. Freeze the three natural score coefficients,
                    # differentiating only the network outputs they multiply.
                    norm = v.square().sum(1, keepdim=True)
                    sq = delta.square().sum(1, keepdim=True)
                    dot = (v * delta).sum(1, keepdim=True)
                    ds = 2 * sigma * (sq + dot.square() - sigma.square() * (d + 2 * norm + norm.square()))
                    dv = sigma.square() * (dot * delta + sq * v - 2 * sigma.square() * (1 + norm) * v)
                terms.append((mean * delta + v * dv).sum(1) + (sigma * ds).squeeze(1))
            else:
                block = mean
            blocks.append(block)
            state = self.cell(block, state)
        x = torch.cat(blocks, 1)
        if self.lower is not None:
            x = self.lower + x.sigmoid() * (self.upper - self.lower)
        return x, terms

    def forward(self, preferences):
        return self._generate(preferences)[0]

    def evolution_loss(self, preferences, evaluate, *, population=8, generator=None, scalarize=None):
        """Rank the samples per preference. Default to weighted Tchebycheff."""
        if type(population) is not int or population < 2:
            raise ValueError("population must be at least two")
        rays = preferences.repeat_interleave(population, dim=0)
        x, terms = self._generate(rays, generator, sample=True)
        with torch.no_grad():
            y = torch.as_tensor(evaluate(x.detach()), device=x.device, dtype=x.dtype)
            if y.shape != rays.shape or not torch.isfinite(y).all():
                raise ValueError("Expected one finite objective vector per sample")
            cost = (y * rays).amax(1) if scalarize is None else scalarize(y, rays)
            if cost.shape != (len(x),) or not torch.isfinite(cost).all():
                raise ValueError("Expected one finite cost per sample")
            order = cost.reshape(-1, population).argsort(1)
            ranks = order.argsort(1).flatten().to(x) + 1
            weights = math.log(population // 2 + 0.5) - ranks.log()
        return -(weights * torch.stack(terms).sum(0)).mean()
