"""Hourly thermal commitment for Case30 and PGLib-UC RTS, using SciPy/HiGHS."""

from time import monotonic
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


class _Rows:
    def __init__(self):
        self.row, self.col, self.val = [], [], []
        self.lower, self.upper = [], []

    def add(self, terms, upper, lower=-np.inf):
        for index, value in terms:
            self.row.append(len(self.lower))
            self.col.append(index)
            self.val.append(value)
        self.lower.append(lower)
        self.upper.append(upper)

    def constraint(self, size):
        matrix = coo_matrix((self.val, (self.row, self.col)), shape=(len(self.lower), size))
        return LinearConstraint(matrix.tocsc(), self.lower, self.upper)


def _thermal(rows, g, columns, pglib):
    """Add trajectory constraints for one thermal unit, including the initial state."""
    u, start, stop, p, reserve, fuel, startup = columns
    lo, hi = g.mw[0], g.mw[-1]
    initial_on = int(g.status > 0)
    remaining = (g.up if initial_on else g.down) - abs(g.status)
    slopes = np.diff(g.cost) / np.diff(g.mw)
    for t in range(len(u)):
        if t < remaining:
            rows.add([(u[t], 1)], initial_on, initial_on)
        change = [(u[t], 1), (start[t], -1), (stop[t], 1)]
        if t:
            change.append((u[t - 1], -1))
        rhs = 0 if t else initial_on
        rows.add(change, rhs, rhs)
        # Given binary on/off states, these windows and the transition equality
        # also force the nonnegative start and stop variables to be binary.
        rows.add([(j, 1) for j in start[max(0, t - g.up + 1):t + 1]] + [(u[t], -1)], 0)
        rows.add([(j, 1) for j in stop[max(0, t - g.down + 1):t + 1]] + [(u[t], 1)], 1)
        rows.add([(u[t], lo), (p[t], -1)], 0)
        headroom = [(p[t], 1), (reserve[t], 1), (u[t], -hi)]
        starting = [(start[t], max(0, hi - g.start_limit))]
        if t + 1 < len(u):
            stopping = [(stop[t + 1], max(0, hi - g.stop_limit))]
            if g.up > 1:
                # The two events cannot coincide. A combined bound tightens the relaxation.
                headroom += stopping
            else:
                rows.add(headroom + stopping, 0)
        rows.add(headroom + starting, 0)
        if not t and g.initial > g.stop_limit:
            rows.add([(stop[t], 1)], 0)

        # PGLib ramps above minimum output. UC.jl uses total MW and separate
        # start/shutdown allowances. Both count spinning reserve in ramp-up.
        offset = lo if pglib else 0.0
        delta = [(p[t], 1), (u[t], -offset)]
        if t:
            delta.extend([(p[t - 1], -1), (u[t - 1], offset)])
        previous = 0 if t else g.initial - offset * initial_on
        up = delta + [(reserve[t], 1)]
        down = [(i, -v) for i, v in delta]
        if not pglib:
            up.append((start[t], g.ramp_up - g.start_limit))
            down.append((stop[t], g.ramp_down - g.stop_limit))
        rows.add(up, g.ramp_up + previous)
        rows.add(down, g.ramp_down - previous)

        # Convex piecewise production cost, including the intercept at minimum MW.
        for j, slope in enumerate(slopes):
            rows.add([(p[t], slope), (u[t], g.cost[j] - slope * g.mw[j]), (fuel[t], -1)], 0)

        # Incremental cold-start costs apply unless there was a sufficiently
        # recent shutdown. Include pre-horizon time spent offline.
        base = g.startup[0][1]
        rows.add([(start[t], base), (startup[t], -1)], 0)
        for lag, cost in g.startup[1:]:
            if g.status < 0 and t - g.status < lag:
                continue
            recent = stop[max(0, t - lag + 1):t]
            rows.add([(start[t], cost), (startup[t], -1)]
                     + [(j, base - cost) for j in recent], 0)


def _separate(rows, grid, factors, caps, dispatch, p, seen):
    """Cut the strongest violated topology per hour and line, then re-solve."""
    injection = dispatch @ grid.generators.T - grid.loads
    flows = (factors @ injection.T).transpose(2, 0, 1)
    worst = np.abs(flows).argmax(axis=1)
    times, lines = np.where(np.abs(flows).max(axis=1) > caps[:, None] + 1e-5)
    for t, line in zip(times, lines):
        k = worst[t, line]
        key = t, k, line
        if key in seen:
            raise RuntimeError("SCUC security cut still violated after re-solve")
        seen.add(key)
        factor = factors[k, line]
        load = factor @ grid.loads[t]
        rows.add(zip(p[t], factor @ grid.generators), load + caps[t], load - caps[t])
    return len(times)


def dispatch(case, policy, *, gap, seconds, allow_incumbent=False):
    """Use three consecutive block caps (MW) or additional start prices (USD)."""
    hours, count = len(case.demand), len(case.units)
    pglib = case.grid is None
    n = hours * count
    u, start, stop, p, reserve, fuel, startup = indices = np.arange(7 * n).reshape(7, hours, count)
    renewable = np.arange(7 * n, 7 * n + hours)
    size = 7 * n + hours
    cost, lower = np.zeros(size), np.zeros(size)
    upper, integer = np.full(size, np.inf), np.zeros(size, dtype=int)
    integer[u] = 1
    upper[u] = upper[start] = upper[stop] = 1
    cost[fuel] = cost[startup] = 1
    if pglib:
        cost[start] = policy[:, None]
    lower[renewable] = case.renewable_min.sum(axis=1)
    upper[renewable] = case.renewable_max.sum(axis=1)
    rows = _Rows()
    for j, g in enumerate(case.units):
        if g.must_run:
            lower[u[:, j]] = 1
        if not g.eligible:
            upper[reserve[:, j]] = 0
        _thermal(rows, g, indices[:, :, j], pglib)
    for t in range(hours):
        rows.add([(i, 1) for i in p[t]] + [(renewable[t], 1)], case.demand[t], case.demand[t])
        rows.add([(i, -1) for i in reserve[t]], -case.reserve[t])

    factors = None if pglib else case.grid.factors()
    seen = set()
    deadline = monotonic() + seconds
    while True:
        constraint = rows.constraint(size)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("UC time budget exhausted before security checks completed")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
            sol = milp(cost, integrality=integer, bounds=Bounds(lower, upper), constraints=constraint,
                       options={"mip_rel_gap": gap, "time_limit": remaining,
                                "threads": 1, "parallel": False})
        if sol.status == 1 and (not allow_incumbent or sol.x is None):
            raise TimeoutError(f"UC time budget exhausted, final MIP gap: {sol.mip_gap}")
        if sol.status not in (0, 1) or sol.x is None:
            raise RuntimeError(f"UC optimization failed: {sol.message}")
        if pglib or not _separate(rows, case.grid, factors, policy, sol.x[p], p, seen):
            break

    # With no network or renewable costs, an aggregate dispatch is exact.
    # Recover a feasible per-generator schedule by proportional headroom.
    span = case.renewable_max - case.renewable_min
    total = span.sum(1)
    fraction = np.divide(sol.x[renewable] - lower[renewable], total,
                         out=np.zeros(hours), where=total > 0)
    result = dict(commitment=sol.x[u], dispatch=sol.x[p], reserve=sol.x[reserve],
                  renewable=case.renewable_min + span * fraction[:, None],
                  mip_gap=float(sol.mip_gap), cuts=len(seen), inner_objective=float(sol.fun),
                  status="time_limit" if sol.status == 1 else "solved")
    result.update(verify(case, result, policy))
    return result


def verify(case, result, policy, tol=1e-4):
    """Reconstruct transitions, operating costs and security from the primal schedule."""
    hours, count = len(case.demand), len(case.units)
    errors = {}

    def check(key, excess):
        values = np.asarray(excess)
        if not np.isfinite(values).all():
            raise RuntimeError(f"Non-finite {key}")
        errors[key] = max(errors.get(key, 0.0), float(values.max(initial=0)))

    u, p, r, green = (np.asarray(result[key]) for key in
                      ("commitment", "dispatch", "reserve", "renewable"))
    if (any(a.shape != (hours, count) for a in (u, p, r))
            or green.shape != case.renewable_min.shape):
        raise ValueError("Invalid UC schedule dimensions")
    on = np.rint(u).clip(0, 1)
    check("binary", abs(on - u))
    check("renewable", case.renewable_min - green)
    check("renewable", green - case.renewable_max)
    check("balance", abs(p.sum(1) + green.sum(1) - case.demand))
    check("reserve", -r)
    check("reserve", case.reserve - r.sum(1))

    starts = np.zeros(hours, dtype=int)
    cost = 0.0
    for j, g in enumerate(case.units):
        online, output, spin = on[:, j], p[:, j], r[:, j]
        if g.must_run:
            check("must_run", 1 - online)
        if not g.eligible:
            check("reserve", spin)
        check("limits", online * g.mw[0] - output)
        check("limits", output + spin - online * g.mw[-1])
        cost += float(online @ np.interp(output, g.mw, g.cost))
        duration, prior, prior_spin = g.status, g.initial, 0.0
        for t, running in enumerate(online):
            starting = running and duration < 0
            stopping = not running and duration > 0
            if starting:
                check("minimum_time", g.down + duration)
                check("startup", output[t] + spin[t] - g.start_limit)
                starts[t] += 1
                cost += max((c for lag, c in g.startup if lag <= -duration), default=0.0)
            if stopping:
                check("minimum_time", g.up - duration)
                check("shutdown", prior + prior_spin - g.stop_limit)
            delta = output[t] - prior
            if case.grid is None:
                delta -= g.mw[0] * (running - int(duration > 0))
            if case.grid is None or not starting:
                check("ramp", delta + spin[t] - g.ramp_up)
            if case.grid is None or not stopping:
                check("ramp", -delta - g.ramp_down)
            prior, prior_spin = output[t], spin[t]
            duration = max(duration, 0) + 1 if running else min(duration, 0) - 1

    metrics = dict(cost_usd=cost, starts=int(starts.sum()), starts_by_hour=starts)
    inner = cost
    if case.grid is None:
        inner += float(starts @ policy)
    else:
        # Recompute angles from nodal balances for every topology, independently
        # of the shift-factor cuts chosen by the optimization model.
        grid = case.grid
        injections = p @ grid.generators.T - grid.loads
        peaks = []
        for b in grid.susceptance:
            branch = b[:, None] * grid.incidence
            angles = np.linalg.solve(grid.incidence.T @ branch, injections.T)
            flow = branch @ angles
            check("nodal_balance", abs(grid.incidence.T @ flow - injections.T))
            peaks.append(np.abs(flow).max(0))
        worst = np.max(peaks, axis=0)
        check("line_limit", worst - policy)
        metrics.update(peak_flow_mw=float(worst.max()), hourly_peak_mw=worst,
                       outages_checked=len(peaks) - 1)
    check("relative_cost", abs(result["inner_objective"] - inner) / max(1, abs(inner)))
    if max(errors.values()) > tol:
        raise RuntimeError(f"UC schedule failed verification: {errors}")
    return dict(**metrics, feasible=True, residuals=errors)
