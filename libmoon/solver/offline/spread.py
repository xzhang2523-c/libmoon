"""Offline SPREAD (Section 4.1). Only a frozen design table is accepted."""

import numpy as np
import torch
from torch import nn

from libmoon.solver.gradient.methods.spread_solver import SPREADSolver


class OfflineSPREAD:
    """Fit a differentiable proxy, then generate a finite set without an oracle."""

    def __init__(self, bounds, *, surrogate_steps=500, seed=0, **solver_options):
        box = np.asarray(bounds, dtype=float)
        if (
            box.ndim != 2
            or box.shape[0] != 2
            or box.shape[1] == 0
            or not np.isfinite(box).all()
            or (box[0] >= box[1]).any()
        ):
            raise ValueError("Expected finite strict lower and upper bounds")
        if type(surrogate_steps) is not int or surrogate_steps < 1:
            raise ValueError("surrogate_steps must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Invalid seed")
        self.lbound, self.ubound = box.copy()
        self.n_var = box.shape[1]
        self.steps, self.seed, self.options = surrogate_steps, seed, solver_options
        self.model = None

    def _unit(self, x):
        return (x - x.new_tensor(self.lbound)) / x.new_tensor(self.ubound - self.lbound)

    @torch.enable_grad()
    def fit(self, X, Y):
        self.model = None
        x, y = (
            torch.as_tensor(v, dtype=torch.float64, device="cpu").detach().clone() for v in (X, Y)
        )
        if (
            x.ndim != 2
            or y.ndim != 2
            or len(x) != len(y)
            or len(x) < 2
            or x.size(1) != self.n_var
            or y.size(1) < 2
            or not torch.isfinite(x).all()
            or not torch.isfinite(y).all()
            or (self._unit(x) < 0).any()
            or (self._unit(x) > 1).any()
        ):
            raise ValueError("Expected finite paired, in-bounds offline designs and objectives")
        self.n_obj = y.size(1)
        self.center = y.mean(0)
        self.scale = y.std(0, unbiased=False)
        self.scale[self.scale == 0] = 1
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            model = nn.Sequential(
                nn.Linear(self.n_var, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, self.n_obj),
            ).double()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
            unit, values = self._unit(x), (y - self.center) / self.scale
            for _ in range(self.steps):
                idx = torch.randint(len(x), (min(len(x), 128),))
                loss = (model(unit[idx]) - values[idx]).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite surrogate training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        self.model = model.eval().requires_grad_(False)
        self.designs = x
        return self

    def evaluate(self, x):
        """Predict unscaled objectives, keeping derivatives with respect to designs."""
        if self.model is None:
            raise RuntimeError("Call fit with offline data first")
        return self.model(self._unit(x)) * self.scale + self.center

    def select(self, count):
        if self.model is None:
            raise RuntimeError("Call fit with offline data first")
        if type(count) is not int or count < 2:
            raise ValueError("Select at least two candidates")
        rng = np.random.default_rng(self.seed)
        x = rng.uniform(self.lbound, self.ubound, (count, self.n_var))
        solver = SPREADSolver(self, seed=self.seed, **self.options)
        result = solver.solve(x, training_designs=self.designs)
        return dict(
            x=result["x"],
            y_pred=result["y"],
            predicted_front_indices=result["nondominated_indices"],
            surrogate_evaluations=result["point_evaluations"],
            true_evaluations=0,
        )
