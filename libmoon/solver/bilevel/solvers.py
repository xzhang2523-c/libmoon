"""Bilevel minimization with a scalar lower and a vector upper loss."""

import torch

from ._core import Bilevel, PreferenceBilevel, checked, counts, grad, jacobian, positive, weights


class MOMLSolver(Bilevel):
    """MOML, Algorithm 1. Unroll lower gradient descent and apply upper MGDA."""

    def __init__(self, lower, upper, *, n_epoch=100, step_size=0.05,
                 inner_steps=5, inner_lr=0.1):
        super().__init__(lower, upper, n_epoch, step_size)
        counts(inner_steps=inner_steps)
        positive(inner_lr=inner_lr)
        self.inner_steps, self.inner_lr = inner_steps, inner_lr

    @torch.enable_grad()
    def solve(self, x, y):
        """Restart the inner loop from y for each x, including terminal evaluation."""
        x, y0 = self.start(x, y)
        for _ in range(self.n_epoch):
            adapted = self.inner(x, y0, unroll=True)
            rows = jacobian(self.f(x, adapted), x)
            w = weights(rows)
            x = checked(x - self.step_size * (w @ rows)).detach().requires_grad_()
        return self.result(x, self.inner(x, y0), weights=w)


class FORUMSolver(Bilevel):
    """FORUM, Algorithm 1. First-order value-gap correction with weight averaging."""

    def __init__(self, lower, upper, *, n_epoch=100, step_size=0.05, inner_steps=5,
                 inner_lr=0.1, rho=1., beta=None):
        super().__init__(lower, upper, n_epoch, step_size)
        counts(inner_steps=inner_steps)
        positive(inner_lr=inner_lr, rho=rho)
        if beta is not None:
            positive(beta=beta)
            if beta > 1:
                raise ValueError("beta must be at most one")
        self.inner_steps, self.inner_lr = inner_steps, inner_lr
        self.rho, self.beta = rho, beta

    @torch.enable_grad()
    def solve(self, x, y):
        """Jointly update x and y. Stop derivatives through the inner minimizer."""
        x, y = self.start(x, y)
        w = x.new_full((self.m,), 1 / self.m)
        for k in range(self.n_epoch):
            y_hat = self.inner(x.detach(), y)
            q = self.g(x, y) - self.g(x, y_hat)
            gap = torch.cat(grad(q, x, y))
            rows = jacobian(self.f(x, y), x, y)
            target, pi, normal = weights(rows, gap=gap, rho=self.rho)
            beta = self.beta if self.beta is not None else (k + 1) ** -0.5
            w = torch.lerp(w, target, beta)
            direction = w @ rows + (w @ pi).clamp_min(0) * normal
            dx, dy = direction.split((x.numel(), y.numel()))
            x = checked(x - self.step_size * dx).detach().requires_grad_()
            y = checked(y - self.step_size * dy).detach().requires_grad_()
        return self.result(x, y, weights=w)


def _cg(matvec, b, v, steps):
    """Warm-started conjugate gradients for a positive definite lower Hessian."""
    r = b - matvec(v)
    p, rr = r, r @ r
    threshold = torch.finfo(b.dtype).eps ** 2 * torch.maximum(rr, b @ b)
    for _ in range(steps):
        if rr <= threshold:
            break
        hp = matvec(p)
        curvature = p @ hp
        if curvature <= 0:
            raise ValueError("CG requires positive lower curvature. Check strong convexity.")
        alpha = rr / curvature
        v, r = v + alpha * p, r - alpha * hp
        new_rr = r @ r
        p, rr = r + (new_rr / rr) * p, new_rr
    return checked(v)


class WCMHGDSolver(PreferenceBilevel):
    """WC-MHGD with deterministic CG or stochastic truncated Neumann products.

    Use mode='neumann' with sample_lower and sample_upper for mini-batches.
    Each call should draw fresh data. The full callbacks evaluate terminal results.
    """

    def __init__(self, lower, upper, *, n_epoch=100, step_size=0.05, inner_steps=5,
                 inner_lr=0.1, linear_steps=5, mode="cg", eta=0.1, u=1.,
                 sample_lower=None, sample_upper=None):
        super().__init__(lower, upper, n_epoch, step_size, sample_lower, sample_upper)
        counts(inner_steps=inner_steps, linear_steps=linear_steps)
        positive(inner_lr=inner_lr, eta=eta, u=u)
        if mode not in ("cg", "neumann"):
            raise ValueError("mode must be cg or neumann")
        if sample_lower is not None and mode != "neumann":
            raise ValueError("Use sampling callbacks with mode='neumann'")
        self.inner_steps, self.inner_lr = inner_steps, inner_lr
        self.linear_steps, self.mode, self.eta, self.u = linear_steps, mode, eta, u

    def _run(self, x, y, r, ref):
        vs = [torch.zeros_like(y) for _ in range(self.m)]
        for _ in range(self.n_epoch):
            y = self.inner(x.detach(), y)
            f = self.f(x, y)
            partials = [grad(fi, x, y, keep=True) for fi in f]
            value = self.g(x, y)
            gy, = grad(value, y, graph=True)
            rhs = [fy for _, fy in partials]
            if self.mode == "cg":
                def matvec(v):
                    return grad(gy, y, vector=v, keep=True)[0]

                vs = [_cg(matvec, b, v, self.linear_steps) for b, v in zip(rhs, vs)]
            else:
                # A shared Hessian sample for each order, independent of the cross term.
                vs = list(rhs)
                for _ in range(self.linear_steps):
                    h = gy
                    if self.sample_lower is not None:
                        h, = grad(self.g(x, y), y, graph=True)
                    rhs = [b - self.eta * grad(h, y, vector=b, keep=True)[0] for b in rhs]
                    vs = [v + b for v, b in zip(vs, rhs)]
                vs = [self.eta * v for v in vs]
            rows = torch.stack([fx - grad(gy, x, vector=v, keep=True)[0]
                                for (fx, _), v in zip(partials, vs)])
            scaled = r[:, None] * rows
            w = weights(scaled, -0.5 * self.u * r * (f.detach() - ref))
            x = checked(x - self.step_size * (w @ scaled)).detach().requires_grad_()
        # Match the returned y to the final x using the evaluation loss.
        return self.result(x, self.inner(x, y, evaluate=True), weights=w)


class WCPenaltySolver(PreferenceBilevel):
    """WC-penalty, projected descent on the joint epigraph and equality penalty.

    The lower loss must be differentiable twice. Convexity in y makes lower
    stationarity sufficient for optimality. Finite penalties allow residual error.
    """

    def __init__(self, lower, upper, *, n_epoch=500, step_size=0.01, u=10., v=10.,
                 sample_lower=None, sample_upper=None):
        super().__init__(lower, upper, n_epoch, step_size, sample_lower, sample_upper)
        positive(u=u, v=v)
        self.u, self.v = u, v

    def _run(self, x, y, r, ref):
        initial = r * (self.f(x, y).detach() - ref)
        rho = initial.max().clamp_min(0)
        slack = rho - initial
        for _ in range(self.n_epoch):
            lower = self.g(x, y)
            f = self.f(x, y)
            h, = grad(lower, y, graph=True)
            error = r * (f - ref) + slack - rho
            loss = 0.5 * (self.u * h.square().sum() + self.v * error.square().sum())
            dx, dy = grad(checked(loss), x, y)
            x = checked(x - self.step_size * dx).detach().requires_grad_()
            y = checked(y - self.step_size * dy).detach().requires_grad_()
            # Simultaneous updates using the same pre-step residual.
            multiplier = self.v * error.detach()
            rho = checked(rho - self.step_size * (1 - multiplier.sum()))
            slack = checked(slack - self.step_size * multiplier).clamp_min(0)
        return self.result(x, y, rho=rho, slack=slack)
