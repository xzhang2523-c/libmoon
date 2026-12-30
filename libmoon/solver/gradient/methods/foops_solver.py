"""FOOPS, Chen et al. (ICML 2025), Algorithm 1 with projected gradient steps.

Independent LibMOON implementation of https://proceedings.mlr.press/v267/chen25bw.html
"""

import math
from numbers import Real

import torch


def _check_scalar(name, value, *, minimum=0.0, inclusive=False):
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            or (value < minimum if inclusive else value <= minimum)):
        op = ">=" if inclusive else ">"
        raise ValueError(f"{name} must be finite and {op} {minimum}")


class FOOPSSolver:
    """Minimize a scalar preference on the weak Pareto set using first derivatives.

    Each row is an independent start. The differentiable callback preference(x)
    maps one decision of shape (n_var,) to a scalar tensor to minimize. The
    problem must evaluate independent rows and may have box bounds. Use a
    positive penalty gamma or a function gamma(t) of the zero-based outer step.

    alpha and beta are the outer and inner step sizes. tau smooths the maximum,
    ell is the proximal coefficient and theta is the absolute penalty exponent.
    The iteration budget is fixed. Finite inner solves and penalties do not
    guarantee weak Pareto optimality.
    """

    def __init__(self, problem, preference, *, n_epoch=100, inner_steps=10,
                 alpha=0.1, beta=0.05, tau=0.05, ell=1.0, gamma=1.0, theta=1.0):
        if problem.n_obj < 2 or getattr(problem, "n_cons", 0):
            raise ValueError("FOOPS requires multiple objectives and supports only box bounds")
        if not callable(preference):
            raise ValueError("Supply a scalar preference function")
        for name, count in (("n_epoch", n_epoch), ("inner_steps", inner_steps)):
            if type(count) is not int or count < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in (("alpha", alpha), ("beta", beta), ("tau", tau)):
            _check_scalar(name, value)
        _check_scalar("ell", ell, inclusive=True)
        _check_scalar("theta", theta, minimum=1, inclusive=True)
        if not callable(gamma):
            _check_scalar("gamma", gamma)
        self.problem, self.preference = problem, preference
        self.n_epoch, self.inner_steps = n_epoch, inner_steps
        self.alpha, self.beta = alpha, beta
        self.tau, self.ell, self.gamma, self.theta = tau, ell, gamma, theta

    def _objectives(self, x):
        f = self.problem.evaluate(x)
        if (not isinstance(f, torch.Tensor) or f.shape != (len(x), self.problem.n_obj)
                or not f.is_floating_point() or not torch.isfinite(f).all()):
            raise ValueError("Expected finite objective tensors of shape (K, n_obj)")
        if x.requires_grad and not f.requires_grad:
            raise ValueError("The objectives must be differentiable in the decisions")
        return f

    def _merit(self, x, z, fx, fz):
        """Inner objective h(x,z), with z denoting the paper's auxiliary y."""
        smooth_max = self.tau * torch.logsumexp((fz - fx) / self.tau, dim=1)
        return smooth_max + 0.5 * self.ell * (x - z).square().sum(dim=1)

    @torch.enable_grad()
    def solve(self, x_init, *, aux_init=None):
        """Return final x and objective values y, the inner point aux and pre-step histories."""
        x = torch.as_tensor(x_init).detach().clone()
        if (x.ndim != 2 or not len(x) or x.shape[1] != self.problem.n_var
                or not x.is_floating_point() or not torch.isfinite(x).all()):
            raise ValueError("Expected finite floating initial decisions (K, n_var)")
        z = x.clone() if aux_init is None else torch.as_tensor(
            aux_init, dtype=x.dtype, device=x.device).detach().clone()
        if z.shape != x.shape or not torch.isfinite(z).all():
            raise ValueError("aux_init must be finite and match x_init")
        lower, upper = (getattr(self.problem, key, None) for key in ("lbound", "ubound"))
        if lower is not None or upper is not None:
            if lower is None or upper is None:
                raise ValueError("Supply both box bounds")
            lower, upper = (torch.as_tensor(b, dtype=x.dtype, device=x.device)
                            for b in (lower, upper))
            if (any(b.shape not in ((), (x.shape[1],)) for b in (lower, upper))
                    or not torch.isfinite(lower).all() or not torch.isfinite(upper).all()
                    or (lower > upper).any()):
                raise ValueError("Expected finite ordered box bounds")

        def project(point):
            if not torch.isfinite(point).all():
                raise FloatingPointError("Non-finite FOOPS update")
            return point if lower is None else point.clamp(lower, upper)

        x, z = project(x), project(z)
        history, gaps = [], []
        for t in range(self.n_epoch):
            gamma = self.gamma(t) if callable(self.gamma) else self.gamma
            _check_scalar("gamma", gamma)
            x.requires_grad_(True)
            fx = self._objectives(x)
            history.append(fx.detach())

            # Warm-start the inner minimization. Neither loop differentiates
            # through the other loop's trajectory.
            for _ in range(self.inner_steps):
                z.requires_grad_(True)
                h = self._merit(x.detach(), z, fx.detach(), self._objectives(z))
                dz, = torch.autograd.grad(h.sum(), z)
                z = project(z.detach() - self.beta * dz)

            with torch.no_grad():
                fz = self._objectives(z)
            h = self._merit(x, z, fx, fz)
            gap = self.tau * math.log(self.problem.n_obj) - h
            gaps.append(gap.detach())
            losses = [self.preference(row) for row in x]
            if any(not isinstance(v, torch.Tensor) or v.ndim != 0 or not v.requires_grad
                   for v in losses):
                raise ValueError("preference(x) must return a differentiable scalar tensor")
            # An inexact inner solve can give a negative shifted gap.
            phi = torch.stack(losses) + gamma * gap.abs().pow(self.theta)
            if not torch.isfinite(phi).all():
                raise FloatingPointError("Non-finite FOOPS penalized objective")
            dx, = torch.autograd.grad(phi.sum(), x)
            x = project(x.detach() - self.alpha * dx)

        with torch.no_grad():
            y = self._objectives(x)
        return {"x": x.cpu().numpy(), "y": y.cpu().numpy(), "aux": z.cpu().numpy(),
                "y_history": torch.stack(history).cpu().numpy(),
                "gap_history": torch.stack(gaps).cpu().numpy(), "n_iter": self.n_epoch}
