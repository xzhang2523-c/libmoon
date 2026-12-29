"""Zero-order MOO with evolution strategies and population search.

Use solve_moea with pymoo or the native LibMOON backend on bounded problems.
ZerothOrderMOO implements ES-MGDA and ES-LS with explicit query accounting.
It uses the existing antithetic Gaussian ES estimator. Probes are
unclipped: the supplied value function must be defined on all of R^n. An
optional box projects iterates, not probes. This is a basic ES composition,
not an implementation of a named recent zeroth-order MOO paper.
"""
import json
from numbers import Integral
from pathlib import Path

import numpy as np

from libmoon.solver.moea import (
    MOEA_BACKENDS as MOEA_BACKENDS, MOEA_METHODS as MOEA_METHODS, solve_moea as solve_moea,
)
from libmoon.util.zero_order import ES_gradient_estimation


class VectorValueOracle:
    """One call returns all m objectives for one point; no gradient interface.

    `function` accepts shape (1, n) and returns (1, m). Both search and reporting
    calls consume the same vector-query budget. A noisy function must own and
    restore its own state; this first workflow supports deterministic oracles.
    """

    def __init__(self, function, n_var, n_obj, identity, query_budget):
        if (any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1
                for value in (n_var, n_obj, query_budget)) or not identity):
            raise ValueError("Positive integer dimensions/budget and a stable identity are required")
        self.function = function
        self.n_var, self.n_obj = int(n_var), int(n_obj)
        self.identity, self.query_budget = str(identity), int(query_budget)
        self.search_queries = self.reporting_queries = 0

    @property
    def queries(self):
        return self.search_queries + self.reporting_queries

    def value(self, x, *, reporting=False):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (1, self.n_var) or not np.isfinite(x).all():
            raise ValueError("Oracle expects one finite (1, n_var) point")
        if self.queries >= self.query_budget:
            raise RuntimeError("Vector-query budget exhausted")
        # Count the call even if the external function raises or returns invalid data.
        if reporting:
            self.reporting_queries += 1
        else:
            self.search_queries += 1
        value = np.asarray(self.function(x.copy()), dtype=np.float64)
        if value.shape != (1, self.n_obj) or not np.isfinite(value).all():
            raise ValueError("Oracle must return finite shape (1, n_obj)")
        return value

    def evaluate(self, x):
        # The legacy estimator sees only this value interface, with no bounds.
        return self.value(x)


class ZerothOrderMOO:
    """Fixed-step ES gradient estimates followed by MGDA or LS and projection.

    Legacy NumPy RNG state is swapped only during the estimator call and then
    restored, leaving the caller's random stream unchanged. Use serial calls;
    this legacy estimator is not thread-safe. A checkpoint contains the local
    estimator stream, query counters, trajectory, configuration and oracle ID.
    """

    schema = "libmoon.zeroth_order.v1"

    def __init__(self, oracle, x0, *, seed=0, directions=16, sigma=0.05,
                 step_size=0.08, method="mgda", weights=None, bounds=None):
        self.oracle = oracle
        self.x = np.asarray(x0, dtype=np.float64).copy()
        if self.x.shape != (oracle.n_var,) or not np.isfinite(self.x).all():
            raise ValueError("x0 must be a finite vector of n_var entries")
        if (int(directions) != directions or directions < 1 or not np.isfinite(sigma)
                or sigma <= 0 or not np.isfinite(step_size) or step_size <= 0):
            raise ValueError("Positive finite ES and step configuration required")
        if method not in ("mgda", "ls"):
            raise ValueError("Choose mgda or ls")
        if weights is not None and method != "ls":
            raise ValueError("Scalarization weights apply to LS only")
        self.weights = np.asarray(
            np.full(oracle.n_obj, 1 / oracle.n_obj) if weights is None else weights,
            dtype=np.float64)
        if (self.weights.shape != (oracle.n_obj,) or not np.isfinite(self.weights).all()
                or (self.weights < 0).any() or not np.isclose(self.weights.sum(), 1,
                                                                           atol=1e-12, rtol=0)):
            raise ValueError("LS weights must be a finite simplex vector")
        self.bounds = None
        if bounds is not None:
            lo, hi = (np.asarray(v, dtype=np.float64) for v in bounds)
            if (lo.shape != self.x.shape or hi.shape != self.x.shape
                    or not np.isfinite([lo, hi]).all() or (lo >= hi).any()
                    or (self.x < lo).any() or (self.x > hi).any()):
                raise ValueError("Finite ordered bounds must contain x0")
            self.bounds = (lo, hi)
        self.config = dict(seed=int(seed), directions=int(directions), sigma=float(sigma),
                           step_size=float(step_size), method=method,
                           weights=self.weights.tolist() if method == "ls" else None,
                           bounds=None if self.bounds is None else
                           [v.tolist() for v in self.bounds])
        self.rng = np.random.RandomState(seed)
        self.updates = 0
        self.stop_reason = "not_run"
        self.failed = False
        first = self.oracle.value(self.x[None], reporting=True)[0]
        self.history = [dict(update=0, x=self.x.tolist(), objectives=first.tolist(),
                             queries=self.oracle.queries)]

    def step(self):
        if self.failed:
            raise RuntimeError("An oracle failure requires inspection before continuation")
        needed = 2 * self.config["directions"] + 1
        if self.oracle.query_budget - self.oracle.queries < needed:
            self.stop_reason = "query_budget"
            return False
        ambient = np.random.get_state()
        np.random.set_state(self.rng.get_state())
        try:
            jac = ES_gradient_estimation(self.oracle, self.x[None],
                                         self.config["sigma"], self.config["directions"])
        except Exception:
            self.failed = True
            self.stop_reason = "oracle_or_estimator_failure"
            raise
        finally:
            self.rng.set_state(np.random.get_state())
            np.random.set_state(ambient)
        if self.config["method"] == "mgda":
            import torch
            from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
            coefficients = solve_mgda(torch.from_numpy(jac)).detach().cpu().numpy()
        else:
            coefficients = self.weights
        direction = coefficients @ jac
        candidate = self.x - self.config["step_size"] * direction
        if self.bounds is not None:
            candidate = np.clip(candidate, *self.bounds)
        try:
            values = self.oracle.value(candidate[None], reporting=True)[0]
        except Exception:
            self.failed = True
            self.stop_reason = "oracle_reporting_failure"
            raise
        self.x = candidate
        self.updates += 1
        self.history.append(dict(update=self.updates, x=self.x.tolist(),
                                 objectives=values.tolist(), queries=self.oracle.queries,
                                 coefficients=coefficients.tolist(),
                                 estimated_direction_norm=float(np.linalg.norm(direction))))
        return True

    def run(self, updates):
        if int(updates) != updates or updates < 0:
            raise ValueError("updates must be a nonnegative integer")
        for _ in range(int(updates)):
            if not self.step():
                break
        else:
            self.stop_reason = "requested_updates"
        return self.summary()

    def summary(self):
        return dict(method="es_" + self.config["method"], updates=self.updates,
                    vector_queries=self.oracle.queries,
                    search_vector_queries=self.oracle.search_queries,
                    reporting_vector_queries=self.oracle.reporting_queries,
                    scalar_values_returned=self.oracle.queries * self.oracle.n_obj,
                    query_budget=self.oracle.query_budget, stop_reason=self.stop_reason,
                    final_x=self.x.tolist(), final_objectives=self.history[-1]["objectives"],
                    probe_policy="unclipped_global_domain", pareto_optimality="not_certified")

    def state_dict(self):
        rng = self.rng.get_state()
        return dict(schema=self.schema, oracle_id=self.oracle.identity,
                    n_var=self.oracle.n_var, n_obj=self.oracle.n_obj,
                    query_budget=self.oracle.query_budget, config=self.config,
                    x=self.x.tolist(), updates=self.updates, stop_reason=self.stop_reason,
                    failed=self.failed, history=self.history,
                    search_queries=self.oracle.search_queries,
                    reporting_queries=self.oracle.reporting_queries,
                    rng=[rng[0], rng[1].tolist(), int(rng[2]), int(rng[3]), float(rng[4])])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(self.state_dict(), stream, allow_nan=False, indent=2)

    @classmethod
    def load(cls, path, function, *, expected_oracle_id):
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_state_dict(state, function, expected_oracle_id=expected_oracle_id)

    @classmethod
    def from_state_dict(cls, state, function, *, expected_oracle_id):
        """Restore a complete boundary without invoking the value oracle."""
        if state["schema"] != cls.schema or state["oracle_id"] != expected_oracle_id:
            raise ValueError("Checkpoint schema or oracle identity mismatch")
        oracle = VectorValueOracle(function, state["n_var"], state["n_obj"],
                                   expected_oracle_id, state["query_budget"])
        # Restore without invoking the oracle or consuming a query.
        obj = cls.__new__(cls)
        obj.oracle, obj.config = oracle, state["config"]
        obj.x = np.array(state["x"], dtype=np.float64)
        obj.weights = np.array(obj.config["weights"] if obj.config["weights"] is not None
                               else np.full(oracle.n_obj, 1 / oracle.n_obj))
        obj.bounds = None if obj.config["bounds"] is None else tuple(
            np.array(v) for v in obj.config["bounds"])
        obj.updates, obj.stop_reason = state["updates"], state["stop_reason"]
        obj.failed, obj.history = state["failed"], state["history"]
        oracle.search_queries, oracle.reporting_queries = (
            state["search_queries"], state["reporting_queries"])
        rng = state["rng"]
        obj.rng = np.random.RandomState()
        obj.rng.set_state((rng[0], np.array(rng[1], dtype=np.uint32), *rng[2:]))
        return obj
