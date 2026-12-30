"""Security-constrained unit commitment policies for value-only optimizers."""

from functools import cached_property
import os

import numpy as np
import torch

from ..synthetic.mop import BaseMOP
from .instances import SOURCES, fetch_uc_data, load_case

UC_PROBLEMS = {name: 3 for name in SOURCES}

SCUC_PROBLEMS = {
    "SCUC-GMLC-3D": 3,
    "SCUC-GMLC-36D": 36,
    "SCUC-RTS24": 3,
    "SCUC-RTS24-SPEED": 4,
}


class _Policy(BaseMOP):
    """Common value-only batch and pymoo interfaces."""

    def _validate(self, x):
        if x.ndim != 2 or x.shape[1] != self.n_var or x.dtype.kind not in "iuf":
            raise ValueError(f"Expected real policies with {self.n_var} columns")
        if not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
            raise ValueError("Policy entries must be finite and in [0, 1]")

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


class SCUCProblem(_Policy):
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


class BenchmarkUCProblem(_Policy):
    """Three block decisions on a verified UC.jl or IEEE PES PGLib-UC instance.

    Pass data_dir or set LIBMOON_UC_DATA to a directory prepared by
    fetch_uc_data. Constructing or solving a problem never downloads data.
    """

    def __init__(self, name, *, data_dir=None, n_var=None, n_obj=None,
                 gap=0.01, seconds=240, allow_incumbent=False):
        dim = UC_PROBLEMS[name]
        if n_var not in (None, dim) or n_obj not in (None, 2):
            raise ValueError(f"{name} requires {dim} variables and two objectives")
        if not 0 <= gap < 1 or not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("Expected 0 <= gap < 1 and a positive finite time limit")
        super().__init__(dim, 2, np.zeros(dim), np.ones(dim))
        self.problem_name = name
        self.data_dir = data_dir if data_dir is not None else os.getenv("LIBMOON_UC_DATA")
        self.gap, self.seconds = gap, seconds
        if not isinstance(allow_incumbent, bool):
            raise TypeError("allow_incumbent must be a boolean")
        self.allow_incumbent = allow_incumbent
        self.network = name == "SCUC-UCJL30"
        self.hours = 36 if self.network else 48
        self.objective_names = ("cost_usd", "peak_flow_mw" if self.network else "starts")

    @cached_property
    def case(self):
        if self.data_dir is None:
            raise FileNotFoundError("Prepare fetch_uc_data(data_dir) and pass data_dir to get_problem")
        return load_case(self.problem_name, self.data_dir)

    def controls(self, x):
        """Map one policy to hourly flow caps in MW or surcharges in USD/start."""
        x = np.asarray(x)
        self._validate(x[None, :])
        blocks = 120.0 - 65.0 * x if self.network else 5000.0 * x
        return np.repeat(blocks, self.hours // self.n_var)

    def solve(self, x, *, allow_incumbent=None):
        """Verify the schedule. Explicitly opt in to feasible time-limited incumbents."""
        from .commitment import dispatch

        if allow_incumbent is None:
            allow_incumbent = self.allow_incumbent
        if not isinstance(allow_incumbent, bool):
            raise TypeError("allow_incumbent must be a boolean")
        policy = self.controls(x)
        result = dispatch(self.case, policy, gap=self.gap, seconds=self.seconds,
                          allow_incumbent=allow_incumbent)
        result["controls"] = policy
        return result
