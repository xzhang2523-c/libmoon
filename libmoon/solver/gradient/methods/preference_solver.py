"""Preference optimization on a Pareto set, with one decision per start."""

import math

import torch


def _simplex(v):
    """Euclidean projection onto the probability simplex."""
    ordered = v.sort(descending=True).values
    sizes = torch.arange(1, len(v) + 1, device=v.device)
    levels = (ordered.cumsum(0) - 1) / sizes
    return (v - levels[ordered > levels][-1]).clamp_min(0)


def _positive(**settings):
    for key, value in settings.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")


class _PreferenceSolver:
    def __init__(self, problem, preference, n_epoch):
        if not callable(preference) or type(n_epoch) is not int or n_epoch < 1:
            raise ValueError("Supply a scalar preference function and positive integer n_epoch")
        self.problem, self.preference, self.n_epoch = problem, preference, n_epoch

    def _objectives(self, x):
        return self.problem.evaluate(x[None])[0]

    def _clip(self, x):
        if getattr(self.problem, "lbound", None) is None:
            return x
        return x.clamp(x.new_tensor(self.problem.lbound), x.new_tensor(self.problem.ubound))

    def solve(self, x_init, weights=None):
        """Minimize preference(x) from each row, returning paired x, y and weights."""
        x = torch.as_tensor(x_init).detach().clone()
        if (x.ndim != 2 or x.shape[1] != self.problem.n_var or not len(x)
                or not x.is_floating_point() or not torch.isfinite(x).all()):
            raise ValueError("Expected finite floating initial decisions (K, n_var)")
        m = self.problem.n_obj
        w = x.new_full((len(x), m), 1 / m) if weights is None else torch.as_tensor(
            weights, device=x.device, dtype=x.dtype).detach().clone()
        if (w.shape != (len(x), m) or not torch.isfinite(w).all()
                or (w < 0).any() or (w.sum(1) <= 0).any()):
            raise ValueError("Expected one nonnegative, nonzero weight vector per decision")
        results = [self._optimize(self._clip(row), b) for row, b in zip(x, w / w.sum(1, keepdim=True))]
        x, w, history = (torch.stack(t) for t in zip(*results))
        with torch.no_grad():
            y = self.problem.evaluate(x)
        if not all(torch.isfinite(t).all() for t in (x, w, history, y)):
            raise FloatingPointError("Non-finite preference optimization result")
        return {"x": x.cpu().numpy(), "y": y.cpu().numpy(), "weights": w.cpu().numpy(),
                "y_history": history.transpose(0, 1).cpu().numpy(), "n_iter": self.n_epoch}


class PMMSolver(_PreferenceSolver):
    """Pareto majorization-minimization with implicit differentiation.

    preference takes a single decision and returns a scalar loss. The
    weighted Hessian must be invertible. Damping is an optional approximation.
    """

    def __init__(self, problem, preference, *, n_epoch=100, lr_outer=0.1, lr_inner=0.1,
                 inner_steps=1, damping=0.0):
        super().__init__(problem, preference, n_epoch)
        _positive(lr_outer=lr_outer, lr_inner=lr_inner)
        if type(inner_steps) is not int or inner_steps < 1 or damping < 0 or not math.isfinite(damping):
            raise ValueError("Expected positive integer inner_steps and finite nonnegative damping")
        self.lr_outer, self.lr_inner = lr_outer, lr_inner
        self.inner_steps, self.damping = inner_steps, damping

    def _optimize(self, x, w):
        history = []
        for _ in range(self.n_epoch):
            history.append(self._objectives(x).detach())

            def scalarized(z):
                return w @ self._objectives(z)

            h = torch.autograd.functional.hessian(scalarized, x)
            if self.damping:
                h.diagonal().add_(self.damping)
            jac = torch.autograd.functional.jacobian(self._objectives, x)
            df = torch.autograd.functional.jacobian(self.preference, x)
            # Solve once for the adjoint instead of inverting the Hessian.
            w = _simplex(w + self.lr_outer * (jac @ torch.linalg.solve(h.T, df)))
            for _ in range(self.inner_steps):
                grad = torch.autograd.functional.jacobian(scalarized, x)
                x = self._clip(x - self.lr_inner * grad)
        return x, w, torch.stack(history)


class ParetoM3Solver(_PreferenceSolver):
    """Single-loop ParetoM³ with box constraints and moving proximal centers."""

    def __init__(self, problem, preference, *, n_epoch=100, alpha=0.05, beta=0.3,
                 rho=3.0, px=3.0, py=1.0, plambda=3.0, omega=0.4):
        super().__init__(problem, preference, n_epoch)
        _positive(alpha=alpha, beta=beta, rho=rho, px=px, py=py, plambda=plambda, omega=omega)
        if omega >= 1:
            raise ValueError("omega must be in (0, 1)")
        self.alpha, self.beta, self.rho = alpha, beta, rho
        self.px, self.py, self.plambda, self.omega = px, py, plambda, omega

    def _optimize(self, x, w):
        z, xc, zc, wc = x, x, x, w
        history = []
        for _ in range(self.n_epoch):
            history.append(self._objectives(x).detach())
            dx = torch.autograd.functional.jacobian(
                lambda t: self.preference(t) + self.rho * (w @ self._objectives(t)), x)
            dz = torch.autograd.functional.jacobian(lambda t: w @ self._objectives(t), z)
            x = self._clip(x - self.alpha * (dx + self.px * (x - xc)))
            z = self._clip(z - self.beta * (dz + self.py * (z - zc)))
            with torch.no_grad():
                w = _simplex(wc + (self._objectives(z) - self._objectives(x)) / self.plambda)
                xc, zc, wc = (a.lerp(b, self.omega) for a, b in ((xc, x), (zc, z), (wc, w)))
        return x, w, torch.stack(history)
