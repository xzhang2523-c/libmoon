"""Security-constrained unit commitment policies for value-only optimizers."""

import numpy as np
import torch

from ..synthetic.mop import BaseMOP

SCUC_PROBLEMS = {
    "SCUC-GMLC-3D": 3,
    "SCUC-GMLC-36D": 36,
    "SCUC-RTS24": 3,
    "SCUC-RTS24-SPEED": 4,
}


class SCUCProblem(BaseMOP):
    """Evaluate normalized carbon-price policies on a fixed DC network."""

    def __init__(self, name, *, n_var=None, n_obj=None):
        dim = SCUC_PROBLEMS[name]
        if n_var not in (None, dim) or n_obj not in (None, 2):
            raise ValueError(f"{name} requires {dim} variables and two objectives")
        super().__init__(dim, 2, np.zeros(dim), np.ones(dim))
        self.problem_name = name
        self.is_gmlc = name.startswith("SCUC-GMLC")
        self.speed = name.endswith("-SPEED")
        self.hours = 36 if self.is_gmlc else 6
        self.objective_names = ("cost_usd", "seconds" if self.speed else "co2_t")

    def _validate(self, x):
        if x.ndim != 2 or x.shape[1] != self.n_var or x.dtype.kind not in "iuf":
            raise ValueError(f"Expected real policies with {self.n_var} columns")
        if not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
            raise ValueError("Policy entries must be finite and in [0, 1]")

    def prices(self, x):
        """Return the hourly carbon prices for one policy without solving."""
        x = np.asarray(x)
        self._validate(x[None, :])
        x = x.astype(float)
        if self.is_gmlc:
            return np.repeat(100 * x**2, self.hours // self.n_var)
        return np.repeat(130 * x[:3], 2)

    def solve(self, x):
        """Return a checked schedule, scalar objectives and hourly prices."""
        price = self.prices(x)
        if self.is_gmlc:
            from .gmlc import Model, verify

            result = Model().solve(price, gap=0.01, seconds=25)
            residuals, cost, co2, _, _ = verify(result)
            result.update(
                cost_usd=float(cost.sum()),
                co2_t=float(co2.sum()),
                feasible=True,
                residuals=residuals,
            )
        else:
            try:
                from .rts24 import SCUC
            except ModuleNotFoundError as exc:
                if exc.name != "pypower":
                    raise
                raise ImportError(
                    "Install the scuc extra for RTS-24: pip install '.[scuc]'"
                ) from exc
            gap = 10 ** (-3 + 2 * float(x[-1])) if self.speed else 0.01
            result = SCUC(self.hours).solve(price=price, gap=gap, seconds=30)
        result["prices"] = price
        return result

    def _evaluate_numpy(self, x):
        self._validate(x)
        values = np.empty((len(x), 2))
        for i, policy in enumerate(x):
            result = self.solve(policy)
            values[i] = [result[key] for key in self.objective_names]
        return values

    def _evaluate_torch(self, x):
        if x.requires_grad:
            raise ValueError("SCUC is value-only. Use a derivative-free optimizer.")
        if x.is_complex():
            raise ValueError("SCUC policies must be real")
        values = self._evaluate_numpy(x.cpu().double().numpy())
        return torch.as_tensor(values, device=x.device, dtype=torch.float64)

    def as_pymoo(self):
        from pymoo.core.problem import ElementwiseProblem

        policy = self

        class Adapter(ElementwiseProblem):
            def _evaluate(self, x, out, *args, **kwargs):
                try:
                    out["F"] = policy.evaluate(x)[0]
                    out["G"] = [0.0]
                except (TimeoutError, RuntimeError):
                    out["F"] = [np.inf, np.inf]
                    out["G"] = [1.0]

        return Adapter(n_var=self.n_var, n_obj=2, xl=0.0, xu=1.0, n_ieq_constr=1)
