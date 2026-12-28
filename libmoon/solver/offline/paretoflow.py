"""Continuous ParetoFlow with predictor guidance and neighboring evolution."""

import math

import torch
from torch.nn import functional as F

from ._continuous import ContinuousData, directions, mlp, positive_int


class ParetoFlow:
    """Train on a fixed minimization table and return one design per direction.

    A shared multi-output predictor estimates normalized improvements. The
    archive uses predictions only. Its members need independent evaluation.
    """

    def __init__(self, *, hidden=128, seed=0):
        positive_int(hidden=hidden)
        self.hidden, self.seed = hidden, seed

    def fit(self, x, y, *, steps=1000, batch_size=128, lr=1e-3):
        positive_int(steps=steps, batch_size=batch_size)
        self.data = ContinuousData(x, y)
        x, gain = self.data.x, 1 - self.data.y
        rng = torch.Generator(device=x.device).manual_seed(self.seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.predictor = mlp(x.shape[1], self.hidden, gain.shape[1], x)
            self.field = mlp(x.shape[1] + 1, self.hidden, x.shape[1], x)
        optimizer = torch.optim.Adam([*self.predictor.parameters(), *self.field.parameters()], lr=lr)
        self.losses = []
        for _ in range(steps):
            idx = torch.randint(len(x), (batch_size,), device=x.device, generator=rng)
            clean = x[idx]
            noise = torch.empty_like(clean).normal_(generator=rng)
            t = x.new_empty(len(idx), 1).uniform_(generator=rng)
            velocity = self.field(torch.cat((noise.lerp(clean, t), t), 1))
            loss = F.mse_loss(velocity, clean - noise) + F.mse_loss(self.predictor(clean), gain[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite flow training loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.losses.append(loss.item())
        optimizer.zero_grad()
        return self

    def _field(self, z, t):
        return self.field(torch.cat((z, z.new_full((*z.shape[:-1], 1), t)), -1))

    @torch.no_grad()
    def sample(self, count, *, steps=50, neighbors=5, offspring=5, guidance=1.0,
               noise=0.1, start=0.8, seed=None):
        """Euler sampling, local cone filtering and a per-direction archive."""
        if not hasattr(self, "field"):
            raise RuntimeError("Call fit before sample")
        positive_int(count=count, steps=steps, neighbors=neighbors, offspring=offspring)
        if not (0 <= start < 1 and 0 <= noise < math.inf and 0 <= guidance < math.inf):
            raise ValueError("Invalid guidance, noise or start time")
        x, y = self.data.x, self.data.y
        rng = torch.Generator(device=x.device).manual_seed(self.seed if seed is None else seed)
        weights = directions(count, y.shape[1], x)
        unit = F.normalize(weights, dim=1)
        angles = (unit @ unit.T).clamp(-1, 1).acos()
        sorted_angles, order = angles.sort(1)
        cone = (sorted_angles[:, 1:1+y.shape[1]].mean(1) if count > 1
                else x.new_full((1,), math.pi))
        near = order[:, :neighbors]
        z = x.new_empty(count, x.shape[1]).normal_(generator=rng)
        best = x.new_full((count,), -torch.inf)
        archive = z.clone()
        dt = 1 / steps
        for i in range(steps):
            t, s = i / steps, (i + 1) / steps
            if t >= start and t > 0:
                with torch.enable_grad():
                    current = z.detach().requires_grad_()
                    velocity = self._field(current, t)
                    clean = current + (1 - t) * velocity
                    score = (self.predictor(clean) * weights).sum()
                    gradient, = torch.autograd.grad(score, current)
                velocity = velocity + guidance * (1 - t) / t * gradient
            else:
                velocity = self._field(z, t)
            z = z + dt * velocity
            if s < start:
                continue
            eps = x.new_empty(count, offspring, x.shape[1]).normal_(generator=rng)
            pool = z[:, None] + noise * math.sqrt(dt) * eps
            clean = pool + (1 - s) * self._field(pool, s)
            # Score only realizable designs, within the observed coordinate box.
            clean = clean.clamp(x.amin(0), x.amax(0))
            gains = self.predictor(clean)[near].flatten(1, 2)
            angle = (F.normalize(gains, dim=-1) * unit[:, None]).sum(-1).clamp(-1, 1).acos()
            valid = angle <= cone[:, None]
            # If the cone is empty, keep the closest angular candidate.
            valid = valid | ((~valid.any(1, keepdim=True)) & (angle == angle.amin(1, keepdim=True)))
            score = (gains * weights[:, None]).sum(-1).masked_fill(~valid, -torch.inf)
            value, column = score.max(1)
            row = torch.arange(count, device=x.device)
            z = pool[near].flatten(1, 2)[row, column]
            selected = clean[near].flatten(1, 2)[row, column]
            archive = torch.where((value > best)[:, None], selected, archive)
            best = best.maximum(value)
        if not torch.isfinite(best).all():
            raise FloatingPointError("Non-finite archive scores")
        return self.data.restore(archive)
