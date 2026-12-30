"""Shared validation, differentiation and small convex subproblems."""

from math import isfinite
from numbers import Real

import numpy as np
import torch
from scipy.optimize import minimize


def positive(**params):
    for name, value in params.items():
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")


def counts(**params):
    for name, value in params.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")


def checked(t):
    if not torch.isfinite(t).all():
        raise FloatingPointError("Non-finite bilevel value or derivative")
    return t


def grad(value, *xs, graph=False, keep=False, vector=None):
    """Zero-fill unused direct or mixed partials, including constant derivatives."""
    if not value.requires_grad:
        return tuple(torch.zeros_like(x) for x in xs)
    parts = torch.autograd.grad(value, xs, grad_outputs=vector, create_graph=graph,
                                retain_graph=keep or graph, allow_unused=True)
    return tuple(torch.zeros_like(x) if g is None else checked(g) for x, g in zip(xs, parts))


def jacobian(f, *xs):
    return torch.stack([torch.cat(grad(fi, *xs, keep=True)) for fi in f])


def weights(rows, linear=None, gap=None, rho=None):
    """Minimize ||rows.T @ w||² / 2 + linear.T @ w on the simplex.

    FORUM augments the QP with a nonnegative multiplier on a unit gap
    gradient. Rescaling avoids division by a near-zero squared norm.
    """
    m = len(rows)
    if linear is None:
        linear = rows.new_zeros(m)
    if gap is not None:
        length = gap.norm()
        if length == 0:
            return weights(rows), rows.new_zeros(m), gap
        normal = gap / length
        # Eq. (10) times ||grad q||. The last QP variable is gamma * ||grad q||.
        pi = rho * length - rows @ normal
        rows = torch.cat((rows, normal[None]))
        linear = torch.cat((linear, (-0.5 * rho * length).view(1)))
    elif m == 2:
        diff = rows[0] - rows[1]
        denom = diff @ diff
        b = linear[1] - linear[0] - diff @ rows[1]
        if denom == 0:
            a = 0.5 * (1 + b.sign())
        else:
            a = (b / denom).clamp(0, 1)
        return checked(torch.stack((a, 1 - a)))

    matrix = rows.double()
    gram = checked(matrix @ matrix.T).detach().cpu().numpy()
    c = checked(linear).detach().double().cpu().numpy()
    scale = max(np.max(np.abs(gram)), np.max(np.abs(c)), 1e-30)
    gram, c = gram / scale, c / scale
    one = np.zeros(len(rows))
    one[:m] = 1.
    start = one / m
    constraints = [dict(type="eq", fun=lambda z: one @ z - 1., jac=lambda z: one)]
    if gap is not None:
        bound = np.r_[-pi.detach().double().cpu().numpy(), 1.]
        start[-1] = max(0., -bound @ start)
        constraints.append(dict(type="ineq", fun=lambda z: bound @ z, jac=lambda z: bound))
    result = minimize(lambda z: 0.5 * z @ gram @ z + c @ z, start,
                      jac=lambda z: gram @ z + c, method="SLSQP",
                      bounds=[(0, None)] * len(rows), constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 200})
    z = result.x
    if (not result.success or not np.isfinite(z).all() or abs(one @ z - 1) > 1e-7
            or z.min() < -1e-7 or (gap is not None and bound @ z < -1e-7)):
        raise RuntimeError(f"Bilevel weight QP failed: {result.message}")
    w = rows.new_tensor(z[:m]).clamp_min(0)
    w = w / w.sum()
    return (w, pi, normal) if gap is not None else w


def _loss(fn, x, y, shape):
    value = fn(x, y)
    if (not isinstance(value, torch.Tensor) or value.device != x.device
            or value.dtype != x.dtype or value.shape != shape):
        raise ValueError(f"Expected a tensor of shape {shape} matching the input dtype and device")
    if not value.requires_grad:
        raise ValueError("Expected a differentiable loss")
    return checked(value)


class Bilevel:
    def __init__(self, lower, upper, n_epoch, step_size):
        if not callable(lower) or not callable(upper):
            raise TypeError("lower and upper must be callable")
        counts(n_epoch=n_epoch)
        positive(step_size=step_size)
        self.lower, self.upper = lower, upper
        self.n_epoch, self.step_size = n_epoch, step_size

    def start(self, x, y):
        for v in (x, y):
            if (not isinstance(v, torch.Tensor) or v.ndim != 1 or not v.numel()
                    or v.dtype not in (torch.float32, torch.float64)):
                raise ValueError("x and y must be nonempty float32 or float64 vectors")
            checked(v)
        if x.dtype != y.dtype or x.device != y.device:
            raise ValueError("x and y must have the same dtype and device")
        x, y = (v.detach().clone().requires_grad_() for v in (x, y))
        f = self.upper(x, y)
        if (not isinstance(f, torch.Tensor) or f.ndim != 1 or len(f) < 2
                or f.dtype != x.dtype or f.device != x.device or not f.requires_grad):
            raise ValueError("upper must return a differentiable vector of at least two losses")
        self.m = len(checked(f))
        return x, y

    def g(self, x, y):
        return _loss(self.lower, x, y, ())

    def f(self, x, y):
        return _loss(self.upper, x, y, (self.m,))

    def inner(self, x, y, *, unroll=False, evaluate=False):
        for _ in range(self.inner_steps):
            value = _loss(self.lower, x, y, ()) if evaluate else self.g(x, y)
            dy, = grad(value, y, graph=unroll)
            y = checked(y - self.inner_lr * dy)
            if not unroll:
                y = y.detach().requires_grad_()
        return y

    def result(self, x, y, **extra):
        residual, = grad(_loss(self.lower, x, y, ()), y)
        return dict(x=checked(x.detach()), y=checked(y.detach()),
                    objectives=_loss(self.upper, x, y, (self.m,)).detach(),
                    residual=checked(residual.norm()),
                    **{k: checked(v.detach()) for k, v in extra.items()})


class SampledBilevel(Bilevel):
    """Optional mini-batch loss callbacks with full-data terminal evaluation."""

    def __init__(self, lower, upper, n_epoch, step_size, sample_lower, sample_upper):
        super().__init__(lower, upper, n_epoch, step_size)
        if sample_lower is not None or sample_upper is not None:
            if not callable(sample_lower) or not callable(sample_upper):
                raise ValueError("Provide both sampling callbacks")
        self.sample_lower, self.sample_upper = sample_lower, sample_upper

    def g(self, x, y):
        return _loss(self.lower if self.sample_lower is None else self.sample_lower, x, y, ())

    def f(self, x, y):
        fn = self.upper if self.sample_upper is None else self.sample_upper
        return _loss(fn, x, y, (self.m,))


class PreferenceBilevel(SampledBilevel):
    @torch.enable_grad()
    def solve(self, x, y, prefs, *, ideal=None):
        """Run independent solves for one or more positive preference rows.

        Returns stacked x, y, raw objectives, lower gradient norms and normalized
        preferences in the original row order. No feasibility filtering is applied.
        """
        x, y = self.start(x, y)
        p = torch.as_tensor(prefs, dtype=x.dtype, device=x.device).detach()
        p = p[None] if p.ndim == 1 else p
        if (p.ndim != 2 or not len(p) or p.shape[1] != self.m or
                not torch.isfinite(p).all() or (p <= 0).any()):
            raise ValueError("prefs must contain finite strictly positive rows of length m")
        p = p / checked(p.sum(1, keepdim=True))
        ref = (x.new_zeros(self.m) if ideal is None else
               torch.as_tensor(ideal, dtype=x.dtype, device=x.device).detach())
        if ref.shape != (self.m,) or not torch.isfinite(ref).all():
            raise ValueError("ideal must be a finite vector of length m")
        results = [self._run(x, y, r, ref) for r in p]
        return dict(prefs=p, **{k: torch.stack([row[k] for row in results]) for k in results[0]})
