"""Small, versioned entry points for deterministic gradient optimization."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable
import json

import numpy as np
import torch

from .util.gradient import jacobian_backend_for
from .util.constant import get_hv_ref
from .metrics import compute_hv, preference_ray_report


@runtime_checkable
class Problem(Protocol):
    n_var: int
    n_obj: int
    problem_name: str

    def evaluate(self, x: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class Preference:
    values: object
    kind: str


@dataclass(frozen=True)
class Termination:
    steps: int = 500
    tol: float | None = None

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        if self.tol is not None and (not np.isfinite(self.tol) or self.tol < 0):
            raise ValueError("tol must be finite and nonnegative")


class GradientMethod(ABC):
    """Return decision gradients, before Adam and projection, for all rows."""
    preference_type = "none"

    @abstractmethod
    def aggregate(self, jacobian, losses, preferences):
        """Map (K,M,D), (K,M), (K,M) to (K,D)."""


_SCALARS = {"ls": "LS", "tche": "Tche", "tch": "Tche", "stch": "STche", "stche": "STche"}
_BUILTINS = {**_SCALARS, "mgda": "MGDA-Adam", "mgda-adam": "MGDA-Adam",
             "mgda-armijo": "MGDA-Armijo", "boxmgda": "BoxMGDA", "epo": "EPO", "pmgda": "PMGDA"}
_CUSTOM = {}


def register_method(name):
    """Register a zero-argument method class locally, without replacing other methods."""
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError("Expected a nonempty method name")
    key = name.lower()

    def register(cls):
        if key in _BUILTINS or key in _CUSTOM or key == "mgdaub":
            raise ValueError("Method name is already registered or reserved")
        if not isinstance(cls, type) or not issubclass(cls, GradientMethod):
            raise TypeError("Expected a GradientMethod subclass")
        if cls.preference_type not in ("none", "scalarization_weight", "objective_ray"):
            raise ValueError("Unknown preference_type")
        _CUSTOM[key] = cls
        return cls

    return register


class Result(dict):
    """Native solver fields plus a common final-state interface."""

    @property
    def x(self):
        return self["x"]

    @property
    def y(self):
        return self["y"]

    def metrics(self, ref_point=None):
        reference = self["hv_ref"] if ref_point is None else ref_point
        report = dict(hv=compute_hv(self.y, ref_point=reference), n_iter=self["n_iter"],
                      stop_reason=self["stop_reason"], preference_type=self["preference_type"])
        if self["preference_type"] == "objective_ray":
            report["ray"] = preference_ray_report(self.y, self["preferences"])
        return report

    def plot(self, ax=None, *, objectives=(0, 1)):
        """Return a Matplotlib Axes without displaying or saving a figure."""
        from matplotlib import pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
        i, j = objectives
        ax.scatter(self.y[:, i], self.y[:, j])
        ax.set(xlabel=f"f{i + 1}", ylabel=f"f{j + 1}")
        return ax


class Recorder:
    """Store and reload result rows and histories. No executable pickle payloads."""

    @staticmethod
    def save(result, path):
        def encode(x):
            if isinstance(x, np.ndarray):
                return {"array": x.tolist(), "dtype": str(x.dtype), "shape": x.shape}
            return x.item()
        data = json.dumps(dict(schema="libmoon.result.v1", result=result),
                          default=encode, allow_nan=False)
        with Path(path).open("x", encoding="utf-8") as stream:
            stream.write(data)

    @staticmethod
    def load(path):
        def decode(value):
            if value.keys() == {"array", "dtype", "shape"}:
                if value["dtype"] not in ("float32", "float64", "int32", "int64", "bool"):
                    raise ValueError("Unsupported recorded dtype")
                return np.asarray(value["array"], dtype=value["dtype"]).reshape(value["shape"])
            return value
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_hook=decode)
        if data["schema"] != "libmoon.result.v1":
            raise ValueError("Unsupported result schema")
        result = Result(data["result"])
        result.metrics()
        return result


def _initial(problem, count, x_init, generator, device, dtype):
    options = dict(dtype=dtype, device=device)
    if x_init is not None:
        x = torch.as_tensor(x_init, **options).detach().clone()
        if x.ndim != 2 or x.shape[1] != problem.n_var or not torch.isfinite(x).all():
            raise ValueError("Expected finite x_init with shape (K,D)")
        if count is None:
            count = len(x)
    elif count is None:
        count = 32
    if type(count) is not int or count <= 0:
        raise ValueError("n_solutions must be a positive integer")
    if x_init is not None and len(x) != count:
        raise ValueError("n_solutions and x_init do not match")
    if not hasattr(problem, "lbound") and not hasattr(problem, "ubound") and x_init is not None:
        return x
    if not hasattr(problem, "lbound") or not hasattr(problem, "ubound"):
        raise ValueError("Supply x_init for unbounded problems or both box bounds")
    lo = torch.as_tensor(problem.lbound, **options)
    hi = torch.as_tensor(problem.ubound, **options)
    if (lo.shape not in ((), (problem.n_var,)) or hi.shape not in ((), (problem.n_var,))
            or not (torch.isfinite(lo).all() and torch.isfinite(hi).all() and (lo <= hi).all())):
        raise ValueError("Invalid box bounds")
    if x_init is None:
        # Sample with a private CPU generator for matching CPU/CUDA starts.
        unit = torch.rand(count, problem.n_var, generator=generator, dtype=dtype).to(device)
        margin = torch.clamp((hi - lo) / 2, max=1e-5)
        x = torch.lerp(lo + margin, hi - margin, unit)
    if (x < lo).any() or (x > hi).any():
        raise ValueError("Initial decisions outside bounds")
    return x


def _preferences(values, kind, k, m, x, generator):
    if isinstance(values, Preference):
        if values.kind != kind:
            raise ValueError("Preference type does not match the method")
        values = values.values
    if values is None:
        if kind == "none" or k == 1:
            return x.new_full((k, m), 1. / m)
        if m == 2:
            t = torch.linspace(.05, .95, k, dtype=x.dtype, device=x.device)
            return torch.stack((t, 1 - t), dim=1)
        values = torch.empty(k, m, dtype=x.dtype).exponential_(generator=generator)
        values = values / values.sum(dim=1, keepdim=True)
    elif kind == "none":
        raise ValueError("This method does not use preferences")
    p = torch.as_tensor(values, dtype=x.dtype, device=x.device).detach().clone()
    if (p.shape != (k, m) or not torch.isfinite(p).all() or (p < 0).any()
            or not (p > 0).any(dim=1).all() or (kind == "objective_ray" and (p == 0).any())):
        raise ValueError("Invalid preference matrix. Rays must be strictly positive")
    return p


def minimize(problem, method="MGDA", *, n_solutions=None, steps=None, device="cpu",
             seed=0, dtype=torch.float64, x_init=None, preferences=None,
             step_size=None, tol=None, termination=None, record_history=True,
             hv_ref=None, jacobian_backend="auto"):
    """Solve a smooth, deterministic, unconstrained or box-bounded problem."""
    from .solver.gradient import GradAggSolver, MGDASolver, EPOSolver, PMGDASolver
    from .solver.gradient.methods import BoxMGDASolver, GradientCallbackSolver

    key = method.lower()
    if key not in _BUILTINS and key not in _CUSTOM:
        raise ValueError("Unknown decision method. For MGDAUB use backward with representation")
    if not isinstance(problem, Problem) or getattr(problem, "n_cons", 0):
        raise ValueError("Expected an unconstrained or box-bounded Problem")
    if dtype not in (torch.float32, torch.float64) or type(seed) is not int:
        raise ValueError("Use float32/float64 decisions and an integer seed")
    if termination is None:
        termination = Termination(500 if steps is None else steps, tol)
    elif not isinstance(termination, Termination) or steps is not None or tol is not None:
        raise ValueError("Choose either Termination or steps/tol")
    if type(record_history) is not bool:
        raise ValueError("record_history must be a bool")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = _initial(problem, n_solutions, x_init, generator, device, dtype)
    custom = _CUSTOM.get(key)
    kind = (custom.preference_type if custom else "scalarization_weight" if key in _SCALARS
            else "objective_ray" if key in ("epo", "pmgda") else "none")
    prefs = _preferences(preferences, kind, len(x), problem.n_obj, x, generator)
    if hv_ref is None:
        hv_ref = get_hv_ref(problem.problem_name, problem.n_obj)
    ref = np.asarray(hv_ref, dtype=float)
    if ref.shape != (problem.n_obj,) or not np.isfinite(ref).all():
        raise ValueError("Expected a finite reference vector")
    backend = jacobian_backend_for(problem, jacobian_backend)
    rate = (1. if key in ("boxmgda", "mgda-armijo") else 1e-3) if step_size is None else step_size
    options = dict(step_size=rate, n_epoch=termination.steps, tol=termination.tol,
                   record_history=record_history, hv_ref=ref)
    if key == "mgda-armijo":
        from .solver.gradient.methods.armijo import solve_armijo
        native = solve_armijo(problem, x, jacobian_backend=backend, **options)
    elif key == "boxmgda":
        if termination.tol is not None:
            raise ValueError("BoxMGDA uses its own stationarity tolerance")
        solver = BoxMGDASolver(problem, step_size=rate, n_epoch=termination.steps,
                               jacobian_backend=backend)
        native = solver.solve(x)
        if not record_history:
            native = {k: native[k] for k in ("x", "y", "n_iter", "stop_reason", "stationarity_norm")}
    else:
        if custom:
            user_method = custom()

            def callback(*, jacobian, losses, preferences, **kwargs):
                return user_method.aggregate(jacobian, losses, preferences)
            solver = GradientCallbackSolver(problem, prefs, callback, preference_meaning=kind, **options)
        elif key in _SCALARS:
            if jacobian_backend != "auto":
                raise ValueError("Scalarization uses a direct VJP, not a Jacobian backend")
            solver = GradAggSolver(problem, prefs, agg_name=_SCALARS[key], **options)
            backend = "scalar_vjp"
        else:
            cls = {"epo": EPOSolver, "pmgda": PMGDASolver}.get(key, MGDASolver)
            solver = cls(problem, prefs, **options)
        solver.jacobian_backend = backend
        native = solver.solve(x)
    native.update(method=_BUILTINS.get(key, method), seed=seed, dtype=str(native["x"].dtype),
                  preferences=prefs.cpu().numpy(), preference_type=kind, hv_ref=ref.copy(),
                  jacobian_backend=backend, record_history=record_history)
    return Result(native)
