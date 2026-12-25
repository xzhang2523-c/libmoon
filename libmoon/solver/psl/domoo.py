"""Offline DOMOO for continuous bounded minimization (Zhu et al., Algorithm 1)."""

import math
import random

import numpy as np
import torch
from torch import nn
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.spatial.distance import cdist


def _mlp(inputs, outputs, width):
    return nn.Sequential(
        nn.Linear(inputs, width, device="cpu", dtype=torch.float32),
        nn.LeakyReLU(),
        nn.Linear(width, width, device="cpu", dtype=torch.float32),
        nn.LeakyReLU(),
        nn.Linear(width, outputs, device="cpu", dtype=torch.float32),
    )


def _matrix(value, columns=None):
    if not isinstance(value, torch.Tensor):
        value = np.ascontiguousarray(value)
    x = torch.as_tensor(value, device="cpu").detach()
    if x.is_complex():
        raise ValueError("Real-valued data required")
    x = x.to(torch.float32)
    if (
        x.ndim != 2
        or min(x.shape) < 1
        or not torch.isfinite(x).all()
        or (columns is not None and x.size(1) != columns)
    ):
        raise ValueError("Expected a nonempty finite matrix of the correct width")
    return x


def _simplex(x):
    """Euclidean projection onto the probability simplex, one row at a time."""
    ordered = x.sort(descending=True).values
    offset = (ordered.cumsum(1) - 1) / torch.arange(1, x.size(1) + 1, device=x.device)
    last = (ordered > offset).sum(1, keepdim=True) - 1
    return (x - offset.gather(1, last)).clamp_min(0)


def _screen(front, values, count, beta, reference):
    """Greedy shifted IGD (Eq. 4) then greedy hypervolume, in normalized units."""
    shifted = front - beta * front.min(axis=1).max()
    distances = cdist(shifted, values)
    best = np.full((len(front), 1), np.inf)
    chosen = []
    available = np.ones(len(values), dtype=bool)
    for _ in range(count // 2):
        residual = np.minimum(best, distances).mean(axis=0)
        residual[~available] = np.inf
        index = int(residual.argmin())
        chosen.append(index)
        available[index] = False
        best = np.minimum(best, distances[:, [index]])
    hv = HV(ref_point=reference)
    while len(chosen) < count:
        # The baseline HV is constant across all additions at this step.
        index = max(np.flatnonzero(available), key=lambda i: hv(values[chosen + [i]]))
        chosen.append(int(index))
        available[index] = False
    return np.asarray(chosen)


class DOMOO:
    """Learn a preference-to-design map from fixed observations on CPU.

    bounds is [lower, upper]. fit(X, Y) uses minimization objectives. predict
    maps simplex preferences to physical decisions. select returns decisions
    and surrogate estimates without access to a true evaluation callback.
    """

    def __init__(
        self,
        bounds,
        *,
        seed=0,
        width=128,
        energy_width=64,
        batch_size=256,
        surrogate_epochs=100,
        energy_epochs=50,
        langevin_steps=42,
        pretrain_steps=200,
        exploration_steps=200,
        nested_steps=100,
        lr=0.001,
        pref_lr=0.05,
        risk_scale=1.0,
        rho=0.05,
        beta=1.0,
    ):
        box = _matrix(bounds)
        if len(box) != 2 or (box[0] >= box[1]).any():
            raise ValueError("bounds must contain strict lower and upper vectors")
        self.low, self.high = box.clone()
        counts = (
            width,
            energy_width,
            batch_size,
            surrogate_epochs,
            energy_epochs,
            langevin_steps,
            pretrain_steps,
            exploration_steps,
            nested_steps,
        )
        if any(type(n) is not int or n < 1 for n in counts):
            raise ValueError("Widths, batch size and training counts must be positive integers")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected a nonnegative 32-bit seed")
        if (
            not all(math.isfinite(v) and v >= 0 for v in (lr, pref_lr, risk_scale, rho, beta))
            or lr == 0
            or pref_lr == 0
        ):
            raise ValueError("Invalid learning rate or risk/scalarization setting")
        self.width, self.energy_width, self.batch_size = width, energy_width, batch_size
        self.surrogate_epochs, self.energy_epochs = surrogate_epochs, energy_epochs
        self.langevin_steps, self.seed = langevin_steps, seed
        self.phases = pretrain_steps, exploration_steps, nested_steps
        self.lr, self.pref_lr, self.risk_scale = lr, pref_lr, risk_scale
        self.rho, self.beta = rho, beta
        self.fitted = False

    def _unit(self, designs):
        x = _matrix(designs, len(self.low))
        if (x < self.low).any() or (x > self.high).any():
            raise ValueError("Designs outside declared bounds")
        return (x - self.low) / (self.high - self.low)

    def _physical(self, unit):
        return self.low + unit * (self.high - self.low)

    def _objectives(self, x):
        return torch.cat([model(x) for model in self.models], dim=1)

    def _train_surrogates(self, x, y):
        self.models = nn.ModuleList(_mlp(x.size(1), 1, self.width) for _ in range(self.m))
        opt = torch.optim.Adam(self.models.parameters(), lr=self.lr)
        schedule = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.98)
        for _ in range(self.surrogate_epochs):
            for idx in torch.randperm(len(x)).split(self.batch_size):
                loss = (self._objectives(x[idx]) - y[idx]).square().mean(0).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            schedule.step()
        self.models.eval().requires_grad_(False)

    def _negative(self, positive):
        # Appendix A.1 uses ascent on utility. Here utility is negative loss.
        x = positive
        eta = 0.002
        for _ in range(self.langevin_steps):
            x = x.detach().requires_grad_()
            utility = -self._objectives(x).mean(1).sum()
            (grad,) = torch.autograd.grad(utility, x)
            x = x.detach() + eta * grad + math.sqrt(eta) * torch.randn_like(x)
        return x.detach()

    def _train_energy(self, good):
        self.energy = _mlp(good.size(1), 1, self.energy_width)
        opt = torch.optim.Adam(self.energy.parameters(), lr=self.lr)
        for _ in range(self.energy_epochs):
            for idx in torch.randperm(len(good)).split(self.batch_size):
                pos = self.energy(good[idx])
                neg = self.energy(self._negative(good[idx]))
                # Contrastive divergence with a small penalty on energy magnitude.
                loss = (pos - neg + 0.01 * (pos.square() + neg.square())).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.energy.eval().requires_grad_(False)
        self.energy_low = self.energy(good).mean()
        self.energy_high = self.energy(self._negative(good)).mean()

    @torch.no_grad()
    def _risk(self, unit):
        gap = self.energy_high - self.energy_low
        if gap <= 1e-8:
            # An uncalibrated energy gap cannot safely direct preference steps.
            return unit.new_full((len(unit), 1), self.risk_scale)
        ratio = (self.energy_high - self.energy(unit)) / gap
        return self.risk_scale * ratio.clamp(0, 1)

    def _scalar(self, designs, prefs):
        f = self._objectives(designs)
        return ((f + 1e-4) * prefs).amax(1) + self.rho * (f * prefs).sum(1)

    def _train_set(self):
        self.mapping = nn.Sequential(_mlp(self.m, len(self.low), self.width), nn.Sigmoid())
        opt = torch.optim.Adam(self.mapping.parameters(), lr=self.lr)
        inverse = self.front.clamp_min(1e-6).reciprocal()
        offline = inverse / inverse.sum(1, keepdim=True)
        distribution = torch.distributions.Dirichlet(self.low.new_ones(self.m))
        pre, explore, nested = self.phases
        self.loss_history = []
        for t in range(pre + explore + nested):
            if t < pre:
                prefs = offline[torch.randint(len(offline), (self.batch_size,))]
            elif t < pre + explore:
                prefs = distribution.sample((self.batch_size,))
            else:
                # Differentiate through the map with respect to the preference
                # only. The outer step then holds the new preference fixed.
                prefs = prefs.detach().requires_grad_()
                unit = self.mapping(prefs)
                (grad,) = torch.autograd.grad(self._scalar(unit, prefs).sum(), prefs)
                prefs = _simplex(prefs.detach() - self.pref_lr * self._risk(unit) * grad)
            loss = self._scalar(self.mapping(prefs), prefs).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite DOMOO training loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.loss_history.append(loss.item())
        self.mapping.eval().requires_grad_(False)
        self.last_preferences = prefs.detach().numpy().copy()

    def fit(self, X, Y):
        self.fitted = False
        x, y = self._unit(X), _matrix(Y)
        if len(x) != len(y) or len(x) < 2 or y.size(1) < 2:
            raise ValueError("Need paired observations and at least two objectives")
        self.m = y.size(1)
        self.ideal = y.amin(0)
        span = y.amax(0) - self.ideal
        self.scale = torch.where(span > 0, span, torch.ones_like(span))
        normalized = (y - self.ideal) / self.scale
        front = NonDominatedSorting().do(normalized.numpy(), only_non_dominated_front=True)
        self.front = normalized[front]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self._train_surrogates(x, normalized)
            self._train_energy(x[front])
            self._train_set()
        self.fitted = True
        return self

    def _check_fitted(self):
        if not self.fitted:
            raise RuntimeError("Call fit before predicting or selecting designs")

    @torch.no_grad()
    def predict(self, preferences):
        self._check_fitted()
        prefs = _matrix(preferences, self.m)
        if (prefs < 0).any() or not torch.allclose(
            prefs.sum(1), prefs.new_ones(len(prefs)), atol=1e-6
        ):
            raise ValueError("Preferences must lie on the simplex")
        return self._physical(self.mapping(prefs)).numpy()

    def _surrogate_search(self, size, generations):
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class Proxy(Problem):
            def _evaluate(_, x, out, *args, **kwargs):
                out["F"] = self._objectives(_matrix(x)).numpy().astype(float)

        proxy = Proxy(n_var=len(self.low), n_obj=self.m, xl=0.0, xu=1.0)
        # Older pymoo releases seed the global NumPy and Python streams.
        saved, saved_python = np.random.get_state(), random.getstate()
        try:
            run = minimize(proxy, NSGA2(pop_size=size), ("n_gen", generations), seed=self.seed)
        finally:
            np.random.set_state(saved)
            random.setstate(saved_python)
        return _matrix(run.pop.get("X"))

    @torch.no_grad()
    def select(
        self, count, *, pool_size=None, surrogate_candidates=None, generations=40, reference=None
    ):
        """Combine two pools, then screen by offline IGD and fill by HV.

        Optional surrogate_candidates and reference use physical design units
        and original minimization objective units, respectively.
        """
        self._check_fitted()
        if type(count) is not int or count < 1 or type(generations) is not int or generations < 1:
            raise ValueError("count and generations must be positive integers")
        if surrogate_candidates is None:
            size = max(32, count) if pool_size is None else pool_size
            if type(size) is not int or size < max(2, count):
                raise ValueError("pool_size must cover the requested count and be at least two")
            other = self._surrogate_search(size, generations)
        else:
            if pool_size is not None:
                raise ValueError("Supplied candidates determine the pool size")
            other = self._unit(surrogate_candidates)
            size = len(other)
        rng = np.random.default_rng(self.seed)
        prefs = _matrix(rng.dirichlet(np.ones(self.m), size=size))
        both = torch.cat((self.mapping(prefs), other))
        _, indices = np.unique(both.numpy(), axis=0, return_index=True)
        indices.sort()
        if len(indices) < count:
            raise ValueError("Too few distinct candidate designs")
        candidates = both[indices]
        values = self._objectives(candidates).numpy().astype(float)
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite DOMOO predictions")
        if reference is None:
            ref = np.full(self.m, 1.1)
        else:
            ref = np.asarray(reference, dtype=float)
            if ref.shape != (self.m,) or not np.isfinite(ref).all():
                raise ValueError("Invalid hypervolume reference")
            ref = (ref - self.ideal.numpy()) / self.scale.numpy()
        keep = _screen(self.front.numpy(), values, count, self.beta, ref)
        return dict(
            x=self._physical(candidates[keep]).numpy(),
            y_pred=values[keep] * self.scale.numpy() + self.ideal.numpy(),
            source=np.where(indices[keep] < size, "psl", "surrogate"),
        )
