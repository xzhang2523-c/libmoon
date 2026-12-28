"""Pareto-conditioned diffusion on continuous minimization data (ICLR 2026)."""

import math

import torch

from ._continuous import ContinuousData, directions, mlp, positive_int


def _reweight(y, bins, k, tau):
    # Count strict dominators in blocks to avoid an N x N x M allocation.
    counts = []
    for block in y.split(128):
        better = (y[:, None] <= block).all(2) & (y[:, None] < block).any(2)
        counts.append(better.sum(0))
    grid = (y * bins).long().clamp(0, bins - 1)
    _, ids, size = torch.unique(grid, dim=0, return_inverse=True, return_counts=True)
    size = size.to(y)
    mean = torch.zeros_like(size).scatter_add_(0, ids, torch.cat(counts).to(y)) / size
    logw = (size / (size + k)).log() - mean / tau
    return logw[ids].softmax(0) * len(y)


class PCD:
    """Fit a denoiser on fixed (x,y) pairs. Sampling never queries an objective.

    The default target sampler uses reference directions in normalized
    improvement space. Pass targets in original objective units to override it.
    """

    def __init__(self, *, hidden=128, bins=10, k=5.0, tau=10.0, dropout=0.15, seed=0):
        positive_int(hidden=hidden, bins=bins)
        if not (0 <= dropout < 1 and 0 <= k < math.inf and 0 < tau < math.inf):
            raise ValueError("Invalid PCD dropout, bin smoothing or temperature")
        self.hidden, self.bins, self.k, self.tau = hidden, bins, k, tau
        self.dropout, self.seed = dropout, seed

    def _denoise(self, x, sigma, y, mask):
        factor = (1 + sigma.square()).rsqrt()
        features = torch.cat((x * factor, sigma.log() / 4, y * mask, mask), 1)
        return x * factor.square() + sigma * factor * self.net(features)

    def fit(self, x, y, *, steps=1000, batch_size=128, lr=1e-3):
        positive_int(steps=steps, batch_size=batch_size)
        self.data = ContinuousData(x, y)
        x, y = self.data.x, self.data.y
        self.weights = _reweight(y, self.bins, self.k, self.tau)
        rng = torch.Generator(device=x.device).manual_seed(self.seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.net = mlp(x.shape[1] + y.shape[1] + 2, self.hidden, x.shape[1], x)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.losses = []
        for _ in range(steps):
            idx = torch.randint(len(x), (batch_size,), device=x.device, generator=rng)
            sigma = (1.2 * x.new_empty(batch_size, 1).normal_(generator=rng) - 1.2).exp()
            noise = x.new_empty(x[idx].shape).normal_(generator=rng)
            mask = x.new_empty(batch_size, 1).bernoulli_(1 - self.dropout, generator=rng)
            pred = self._denoise(x[idx] + sigma * noise, sigma, y[idx], mask)
            mse = (pred - x[idx]).square().mean(1)
            loss = (self.weights[idx] * (1 + sigma[:, 0].pow(-2)) * mse).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite denoising loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.losses.append(loss.item())
        return self

    def _conditions(self, count, n_dirs, rng, extrapolate, jitter):
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
        y = self.data.y
        rays = torch.nn.functional.normalize(directions(min(count, n_dirs), y.shape[1], y), dim=1)
        fronts = NonDominatedSorting().do(y.cpu().numpy())
        chosen = []
        counts = [0] * len(rays)
        while len(chosen) < count:
            for front in fronts:
                gains = 1 - y[front]
                d2 = gains.square().sum(1, keepdim=True) - (gains @ rays.T).square()
                closest = d2.argmin(0).tolist()
                for j, idx in enumerate(closest):
                    chosen.append(y[front[idx]] - extrapolate * rays[j])
                    counts[j] += 1
                used = set(closest)
                for i in range(len(front)):
                    if len(chosen) >= count:
                        break
                    if i not in used:
                        j = min(range(len(rays)), key=counts.__getitem__)
                        chosen.append(y[front[i]] - extrapolate * rays[j])
                        counts[j] += 1
                if len(chosen) >= count:
                    break
        target = torch.stack(chosen[:count])
        return target + jitter * torch.empty_like(target).normal_(generator=rng)

    @torch.no_grad()
    def sample(self, count, *, targets=None, n_dirs=32, extrapolate=0.1, jitter=0.01,
               steps=32, guidance=2.0, seed=None):
        """Generate count designs using classifier-free guidance and Heun steps."""
        if not hasattr(self, "net"):
            raise RuntimeError("Call fit before sample")
        positive_int(count=count, n_dirs=n_dirs, steps=steps)
        if steps < 2 or any(not 0 <= v < math.inf for v in (extrapolate, jitter, guidance)):
            raise ValueError("Need at least two steps and finite nonnegative sampling settings")
        x, y = self.data.x, self.data.y
        rng = torch.Generator(device=x.device).manual_seed(self.seed if seed is None else seed)
        if targets is None:
            target = self._conditions(count, n_dirs, rng, extrapolate, jitter)
        else:
            target = torch.as_tensor(targets, device=x.device, dtype=x.dtype)
            if target.shape != (count, y.shape[1]) or not torch.isfinite(target).all():
                raise ValueError("Expected one finite objective target per design")
            target = (target - self.data.ideal) / self.data.scale
        levels = torch.linspace(80 ** (1/7), 0.002 ** (1/7), steps,
                                dtype=x.dtype, device=x.device).pow(7)
        state = x.new_empty(count, x.shape[1]).normal_(generator=rng) * levels[0]

        def velocity(z, s):
            sigma = s.expand(count, 1)
            base = self._denoise(z, sigma, target, torch.zeros_like(sigma))
            cond = self._denoise(z, sigma, target, torch.ones_like(sigma))
            return (z - base.lerp(cond, guidance)) / s

        for s, t in zip(levels[:-1], levels[1:]):
            v = velocity(state, s)
            trial = state + (t - s) * v
            state = state + (t - s) * (v + velocity(trial, t)) / 2
        return self.data.restore(state - levels[-1] * velocity(state, levels[-1]))
