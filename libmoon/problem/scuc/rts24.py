"""Preventive DC SCUC on PYPOWER RTS-24. All time steps are one hour."""

import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pypower.case24_ieee_rts import case24_ieee_rts
from time import perf_counter

PROFILE = [
    0.63,
    0.61,
    0.60,
    0.59,
    0.60,
    0.65,
    0.72,
    0.78,
    0.82,
    0.85,
    0.87,
    0.88,
    0.86,
    0.83,
    0.82,
    0.84,
    0.89,
    0.93,
    0.94,
    0.90,
    0.85,
    0.78,
    0.71,
    0.66,
]
# Synthetic tCO2/MWh, keyed by nameplate MW
RATES = {12: 0.68, 20: 0.72, 76: 0.96, 100: 0.48, 155: 0.94, 197: 0.39, 350: 1.03, 400: 0, 50: 0}


class SCUC:
    def __init__(self, hours=12, scale=1.0, security=True, offset=0, rating=1.0):
        if rating <= 0 or hours < 1 or not 0 < scale <= 1.05:
            raise ValueError("Check hours and load scale")
        self.config = dict(
            hours=hours, scale=scale, security=security, offset=offset, rating=rating
        )
        d = case24_ieee_rts()
        mask = d["gen"][:, 8] > 0
        g, c = d["gen"][mask], d["gencost"][mask]
        self.bus = g[:, 0].astype(int)
        self.hi, self.lo = g[:, 8], g[:, 9]
        self.up = np.where(self.hi >= 150, 4, 2)
        self.down = np.where(self.hi >= 150, 3, 1)
        self.ramp = self.hi * 0.45
        self.start = c[:, 1]
        # Secant approximation to each online quadratic cost.
        self.mc = c[:, 5] + c[:, 4] * (self.lo + self.hi)
        self.fixed = c[:, 6] - c[:, 4] * self.lo * self.hi
        self.co2 = np.array([RATES[x] for x in self.hi])
        self.T, self.G = hours, len(g)
        self.M = np.eye(24)[self.bus - 1]
        self.load = (
            scale * np.array(PROFILE)[(np.arange(hours) + offset) % 24, None] * d["bus"][:, 2]
        )
        self.D = self.load.sum(1)
        b = d["branch"]
        self.L = len(b)
        self.A = np.eye(24)[b[:, 0].astype(int) - 1] - np.eye(24)[b[:, 1].astype(int) - 1]
        self.y = 1 / (b[:, 3] * np.where(b[:, 8] == 0, 1, b[:, 8]))
        self.networks = []
        for k in range(-1, self.L if security else 0):
            y = self.y.copy()
            if k >= 0:
                y[k] = 0.0
            B = self.A.T @ (y[:, None] * self.A)
            n, labels = connected_components(B, directed=False)
            islands = [np.where(labels == i)[0] for i in range(n)]
            H = (y[:, None] * self.A) @ np.linalg.pinv(B, hermitian=True)
            self.networks.append((H, rating * b[:, 5 if k < 0 else 7], islands, B, y))
        self.p, self.u, self.v, self.w, self.r = np.arange(5 * hours * self.G).reshape(
            5, hours, self.G
        )
        self.N = 5 * hours * self.G
        self.cost, self.em = np.zeros((2, self.N))
        self.cost[self.p], self.cost[self.u], self.cost[self.v] = self.mc, self.fixed, self.start
        self.em[self.p] = self.co2
        integer = np.zeros(self.N)
        integer[self.u] = 1
        self.integer = integer
        ub = np.ones(self.N)
        ub[self.p], ub[self.r] = self.hi, self.ramp
        self.bounds = Bounds(np.zeros(self.N), ub)
        self.rows = []
        self._build()

    def _build(self):
        def row(lo, hi, *terms):
            idx, val = zip(*terms)
            self.rows.append((idx, val, lo, hi))

        inf = np.inf
        for t in range(self.T):
            p, u, v, w, r = (a[t] for a in (self.p, self.u, self.v, self.w, self.r))
            row(self.D[t], self.D[t], *zip(p, np.ones(self.G)))
            row(0.08 * self.D[t], inf, *zip(r, np.ones(self.G)))
            for H, lim, islands, B, y in self.networks:
                for group in islands[1:]:
                    demand = self.load[t, group].sum()
                    row(demand, demand, *zip(p, self.M[:, group].sum(1)))
            for j in range(self.G):
                P, U, V, W, R = p[j], u[j], v[j], w[j], r[j]
                prev = [(self.u[t - 1, j], -1)] if t else []
                row(0, 0, (U, 1), (V, -1), (W, 1), *prev)
                row(
                    -inf,
                    0,
                    (U, -1),
                    *((q, 1) for q in self.v[max(0, t + 1 - self.up[j]) : t + 1, j]),
                )
                row(
                    -inf,
                    1,
                    (U, 1),
                    *((q, 1) for q in self.w[max(0, t + 1 - self.down[j]) : t + 1, j]),
                )
                row(0, inf, (P, 1), (U, -self.lo[j]))
                row(-inf, 0, (P, 1), (R, 1), (U, -self.hi[j]))
                last = [(self.p[t - 1, j], -1)] if t else []
                extra = 0.8 * self.hi[j] - self.ramp[j]
                row(-inf, self.ramp[j], (P, 1), (V, -extra), *last)
                if t:
                    row(-inf, self.ramp[j], (self.p[t - 1, j], 1), (P, -1), (W, -extra))

    def solve(self, price=0.0, cap=None, gap=0.003, seconds=60, emission_only=False, fixed_u=None):
        """Minimize cost + carbon price * emissions, optionally under a CO2 budget."""
        start = perf_counter()
        rows = self.rows.copy()
        if cap is not None:
            rows.append((self.p.ravel(), self.em[self.p].ravel(), -np.inf, cap))
        if fixed_u is not None:
            a = np.asarray(fixed_u)
            if a.shape != self.u.shape or not np.isin(a, [0, 1]).all():
                raise ValueError("Expected binary [T,G] commitment")
            rows.extend(([i], [1], x, x) for i, x in zip(self.u.flat, a.flat))
        obj = self.em if emission_only else self.cost.copy()
        if not emission_only:
            obj[self.p] += np.broadcast_to(price, (self.T,))[:, None] * self.co2
        cuts = set()
        for iteration in range(50):
            ii, jj, vv, lo, hi = [], [], [], [], []
            for i, (j, a, l, h) in enumerate(rows):
                ii.extend([i] * len(j))
                jj.extend(j)
                vv.extend(a)
                lo.append(l)
                hi.append(h)
            mat = coo_matrix((vv, (ii, jj)), shape=(len(rows), self.N)).tocsc()
            left = seconds - (perf_counter() - start)
            if left <= 0:
                raise TimeoutError("No verified incumbent within budget")
            res = milp(
                obj,
                integrality=self.integer,
                bounds=self.bounds,
                constraints=LinearConstraint(mat, lo, hi),
                options={"time_limit": left, "mip_rel_gap": gap},
            )
            if res.x is None:
                raise RuntimeError(res.message)
            x = res.x
            inj = x[self.p] @ self.M - self.load
            before = len(cuts)
            for k, (H, lim, *_) in enumerate(self.networks):
                for t, l in np.argwhere(abs(inj @ H.T) > lim + 1e-6):
                    if (k, t, l) in cuts:
                        continue
                    cuts.add((k, t, l))
                    shift = self.load[t] @ H[l]
                    rows.append((self.p[t], self.M @ H[l], shift - lim[l], shift + lim[l]))
            if len(cuts) == before:
                P, U = x[self.p], np.rint(x[self.u]).astype(int)
                audit = self.evaluate(P, U)
                if not audit["feasible"] or (cap is not None and audit["co2_t"] > cap + 1e-4):
                    raise ValueError(audit)
                return dict(
                    **audit,
                    seconds=perf_counter() - start,
                    gap=float(res.mip_gap),
                    status=int(res.status),
                    cuts=len(cuts),
                    rounds=iteration + 1,
                    dispatch=P.tolist(),
                    commitment=U.tolist(),
                )
        raise RuntimeError("Cut iteration limit")

    def evaluate(self, p, u, tol=1e-5):
        """Independent check using reduced bus matrices for each connected component."""
        p, u = np.asarray(p, float), np.asarray(u, float)
        if (
            p.shape != self.p.shape
            or u.shape != p.shape
            or not (np.isfinite(p).all() and np.isfinite(u).all())
        ):
            raise ValueError("Expected two finite T by G arrays")
        du = np.diff(u, axis=0, prepend=np.zeros_like(u[:1]))
        dp = np.diff(p, axis=0, prepend=np.zeros_like(p[:1]))
        v, w = du.clip(min=0), (-du).clip(min=0)
        err = {}

        def check(name, a):
            err[name] = max(err.get(name, 0.0), float(np.max(a)))

        check("binary", np.minimum(abs(u), abs(1 - u)))
        check("capacity", np.maximum(self.lo * u - p, p - self.hi * u))
        check("ramp", abs(dp) - self.ramp - (0.8 * self.hi - self.ramp) * abs(du))
        check("reserve", 0.08 * self.D - np.minimum(self.hi * u - p, self.ramp).sum(1))
        for t, j in np.argwhere(abs(du) > 0.5):
            length = self.up[j] if du[t, j] > 0 else self.down[j]
            check("duration", abs(u[t : t + length, j] - u[t, j]))
        inj = p @ self.M - self.load
        peak = 0.0
        for k, (_, lim, islands, B, y) in enumerate(self.networks):
            theta = np.zeros_like(inj)
            for group in islands:
                check("balance", abs(inj[:, group].sum(1)))
                a = group[1:]
                if len(a):
                    theta[:, a] = np.linalg.solve(B[np.ix_(a, a)], inj[:, a].T).T
            flow = abs((theta @ self.A.T) * y)
            peak = max(peak, float((flow / lim).max()))
            check("n1" if k else "base", flow - lim)
        return dict(
            cost_usd=float((p * self.mc + u * self.fixed + v * self.start).sum()),
            co2_t=float((p * self.co2).sum()),
            starts=float(v.sum()),
            peak_loading=peak,
            feasible=max(err.values()) <= tol,
            violations=err,
        )
