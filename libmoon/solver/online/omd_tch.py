"""OMD-TCH and AdaOMD-TCH, Liu et al., TMLR 2026, Algorithms 1 and 2.

https://openreview.net/forum?id=MUTRffB3af
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import torch
from torch import Tensor


def _project_simplex(v: Tensor) -> Tensor:
    """Euclidean projection. Shifts leave the projection unchanged."""
    v = v - v.max()
    ordered = v.sort(descending=True).values
    ranks = torch.arange(1, v.numel() + 1, device=v.device, dtype=v.dtype)
    thresholds = (ordered.cumsum(0) - 1) / ranks
    return (v - thresholds.max()).clamp_min(0)


def _constant(value, like: Tensor, name: str) -> Tensor:
    x = torch.as_tensor(value, device=like.device, dtype=like.dtype).detach().clone()
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} must be finite")
    return x


def _rate(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


class OMDTCH:
    """Online Tchebycheff minimization with uniform online-to-batch conversion.

    Pass one floating leaf tensor or an iterable of trainable parameters.
    Each step consumes a differentiable vector of losses for the current
    parameters. The preference is a fixed simplex vector. Optional bounds
    are a (lower, upper) box broadcastable to each parameter. The optional
    reference is subtracted from losses before the dual ascent step.
    """

    def __init__(self, params, preference, *, lr=0.1, dual_lr=0.1, dual="eg",
                 bounds=None, reference=None):
        self._single = isinstance(params, Tensor)
        self._params = (params,) if self._single else tuple(params)
        if not self._params or len(set(map(id, self._params))) != len(self._params):
            raise ValueError("Pass distinct, nonempty trainable parameters")
        first = self._params[0]
        for p in self._params:
            if not (isinstance(p, Tensor) and p.is_leaf and p.requires_grad and p.numel()
                    and p.dtype in (torch.float32, torch.float64) and p.dtype == first.dtype
                    and p.device == first.device and torch.isfinite(p).all()):
                raise ValueError("Expected finite trainable leaves on one device and float32/64 dtype")

        self.lr = _rate(lr, "lr")
        self.dual_lr = _rate(dual_lr, "dual_lr")
        if dual not in ("eg", "pgd"):
            raise ValueError("dual must be 'eg' or 'pgd'")
        self._dual = dual
        w = _constant(preference, first, "preference")
        if (w.ndim != 1 or w.numel() < 2 or (w < 0).any()
                or not torch.isclose(w.sum(), w.new_tensor(1.0), atol=1e-6, rtol=0)):
            raise ValueError("preference must be a simplex vector with at least two entries")
        self._w = w
        self._reference = (torch.zeros_like(w) if reference is None
                           else _constant(reference, w, "reference"))
        if self._reference.shape != w.shape:
            raise ValueError("reference and preference must have the same shape")
        self._bounds = None
        if bounds is not None:
            lo, hi = bounds
            lo, hi = _constant(lo, first, "lower"), _constant(hi, first, "upper")
            for p in self._params:
                if torch.broadcast_shapes(p.shape, lo.shape, hi.shape) != p.shape:
                    raise ValueError("Bounds must broadcast to the parameter shape")
                if ((p < lo) | (p > hi)).any():
                    raise ValueError("Initial parameters must lie inside the box")
            self._bounds = lo, hi

        # Keep EG weights in log space so a small coordinate can recover.
        self._state = (torch.zeros_like(w) if dual == "eg"
                       else torch.full_like(w, 1.0 / w.numel()))
        self.n_steps = 0
        self._mean = None

    @property
    def dual_weights(self) -> Tensor:
        """Simplex weights for the next observation, independent of internal state."""
        return self._state.softmax(0) if self._dual == "eg" else self._state.clone()

    @torch.no_grad()
    def step(self, losses: Tensor) -> None:
        """Apply one simultaneous primal/dual update, leaving .grad buffers alone."""
        if (not isinstance(losses, Tensor) or losses.shape != self._w.shape
                or losses.device != self._w.device or not losses.is_floating_point()
                or not losses.requires_grad):
            raise ValueError("Expected a differentiable loss vector matching preference on the same device")
        values = losses.detach().to(self._w)
        if not torch.isfinite(values).all():
            raise ValueError("Losses must be finite")

        # Both equations use theta_t and lambda_t. Do not update the dual
        # before forming the vector-Jacobian product in equation (4).
        weights = self._w * self.dual_weights
        grads = torch.autograd.grad(losses, self._params, grad_outputs=weights.to(losses),
                                    allow_unused=True)
        if all(g is None for g in grads):
            raise ValueError("The losses are disconnected from all parameters")
        updated = []
        for p, g in zip(self._params, grads):
            if g is not None and not torch.isfinite(g).all():
                raise FloatingPointError("Non-finite primal gradient")
            x = p if g is None else p.add(g, alpha=-self.lr)
            if self._bounds is not None:
                x = x.clamp(*self._bounds)
            if not torch.isfinite(x).all():
                raise FloatingPointError("Non-finite parameter update")
            updated.append(x)

        scores = self._state + self.dual_lr * self._w * (values - self._reference)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite dual update")
        state = scores.log_softmax(0) if self._dual == "eg" else _project_simplex(scores)
        if not torch.isfinite(state).all():
            raise FloatingPointError("Non-finite dual weights")

        # The batch output uses only the T observed iterates, never theta_{T+1}.
        self._observe(values)
        for p, x in zip(self._params, updated):
            if x is not p:
                p.copy_(x)
        self._state = state
        self.n_steps += 1

    def _observe(self, values):
        if self._mean is None:
            self._mean = tuple(p.detach().clone() for p in self._params)
        else:
            for avg, p in zip(self._mean, self._params):
                avg.lerp_(p, 1.0 / (self.n_steps + 1))

    def _average(self):
        return tuple(p.clone() for p in self._mean)

    @torch.no_grad()
    def solution(self) -> Tensor | tuple[Tensor, ...]:
        """Return the detached batch solution without replacing the live iterate.

        A single tensor input returns a tensor. For an iterable, the result
        is a tuple in input order, with the original shapes and dtypes.
        """
        if not self.n_steps:
            raise RuntimeError("Call step before requesting a solution")
        result = self._average()
        return result[0] if self._single else result


@dataclass
class _Entry:
    losses: Tensor
    params: tuple[Tensor, ...]
    mass: float


class AdaOMDTCH(OMDTCH):
    """OMD-TCH with adaptive conversion over trajectory Pareto iterates.

    The arguments and primal/dual steps match OMDTCH. Dominance compares
    observed, unweighted losses, so observations should be comparable across
    rounds. Memory scales with the number of retained iterates.
    """

    def __init__(self, params, preference, *, lr=0.1, dual_lr=0.1, dual="eg",
                 bounds=None, reference=None):
        super().__init__(params, preference, lr=lr, dual_lr=dual_lr, dual=dual,
                         bounds=bounds, reference=reference)
        self._archive: list[_Entry] = []

    @property
    def archive_weights(self) -> tuple[float, ...]:
        """Unnormalized masses in chronological order. Their sum is n_steps."""
        return tuple(e.mass for e in self._archive)

    def _observe(self, values):
        mass = 1.0
        if self._archive:
            previous = torch.stack([e.losses for e in self._archive])
            better = (previous < values).any(dim=1)
            worse = (previous > values).any(dim=1)
            # Equal loss vectors do not dominate each other (Definition 2.1).
            dominators = (better & ~worse).nonzero().flatten().tolist()
            if dominators:
                for i in dominators:
                    self._archive[i].mass += 1.0 / len(dominators)
                return
            dominated = (worse & ~better).nonzero().flatten().tolist()
            for i in reversed(dominated):
                mass += self._archive.pop(i).mass
        snapshot = tuple(p.detach().clone() for p in self._params)
        self._archive.append(_Entry(values.clone(), snapshot, mass))

    def _average(self):
        result = tuple(torch.zeros_like(p) for p in self._params)
        for e in self._archive:
            for avg, p in zip(result, e.params):
                avg.add_(p, alpha=e.mass / self.n_steps)
        return result
