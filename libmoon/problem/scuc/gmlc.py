"""RTS-GMLC preventive SCUC. All power in MW, energy in MWh."""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from time import perf_counter
import warnings

ROOT = Path(__file__).parent


def read(name):
    return pd.read_csv(ROOT / "data" / (name + ".csv"))


T = 36


def series(name):
    df = read("DAY_AHEAD_" + name)
    i = df.index[(df.Month == 7) & (df.Day == 25) & (df.Period == 1)][0]
    block = df.iloc[i : i + T]
    assert list(block.Period) == [t % 24 + 1 for t in range(T)] and list(block.Day) == [
        25 + t // 24 for t in range(T)
    ]
    return block.iloc[:, 4:].reset_index(drop=True)


g, b, l = map(read, ["gen", "bus", "branch"])
ids = g["GEN UID"].tolist()
thermal = g.index[g.Fuel.isin(["Oil", "NG", "Coal", "Nuclear"])].to_numpy()
csp = ids.index("212_CSP_1")
bat = ids.index("313_STORAGE_1")
units = np.r_[thermal, csp]
G = len(units)


def field(name):
    return g[name].to_numpy()[units]


P = g["PMax MW"].to_numpy()
lo = field("PMin MW")
hi = P[units]
ramp = field("Ramp Rate MW/Min") * 60
up = np.ceil(field("Min Up Time Hr")).astype(int)
down = np.ceil(field("Min Down Time Hr")).astype(int)
fuel = field("Fuel Price $/MMBTU")
carbon = field("Emissions CO2 Lbs/MMBTU") * 0.00045359237
heat0 = lo * field("HR_avg_0") / 1000
width = (
    np.diff(g.loc[units, ["Output_pct_" + str(i) for i in range(4)]].to_numpy(), axis=1)
    * hi[:, None]
)
width[:, -1] += hi - lo - width.sum(1)
hr = g.loc[units, ["HR_incr_" + str(i) for i in range(1, 4)]].to_numpy() / 1000
heat0[-1] = 0
hr[-1] = 0
startheat = field("Start Heat Warm MBTU")
mc = (hr * width).sum(1) / (hi - lo)
base = heat0 - mc * lo
M = np.eye(73)[pd.Index(b["Bus ID"]).get_indexer(g["Bus ID"])]
region = b.Area.to_numpy() - 1
area = region[M[units].argmax(1)]
regional = series("regional_Load").to_numpy()
load = (
    regional[:, region]
    * b["MW Load"].to_numpy()
    / b.groupby("Area")["MW Load"].transform("sum").to_numpy()
)
reserve = np.column_stack([series("regional_Spin_Up_R" + str(i)).iloc[:, 0] for i in (1, 2, 3)])
avail = np.tile(P, (T, 1))
for name in ["hydro", "pv", "rtpv", "wind"]:
    a = series(name)
    j = [ids.index(k) for k in a.columns]
    avail[:, j] = np.minimum(a.to_numpy(), P[j])
sun = series("Natural_Inflow").to_numpy().ravel()
A = (
    np.eye(73)[pd.Index(b["Bus ID"]).get_indexer(l["From Bus"])]
    - np.eye(73)[pd.Index(b["Bus ID"]).get_indexer(l["To Bus"])]
)
y = 1 / (l.X * l["Tr Ratio"].replace(0, 1)).to_numpy()
normal = l["Cont Rating"].to_numpy()
emergency = l["STE Rating"].to_numpy()
bridges = [51, 89]
islands = [b.index[b["Bus ID"] == n][0] for n in [207, 307]]
H = []
for k in range(-1, 120):
    Y = y.copy()
    if k >= 0:
        Y[k] = 0
    D = A * Y[:, None]
    H.append(D @ np.linalg.pinv(A.T @ D, hermitian=True))
H = np.array(H)
limits = np.tile(emergency, (121, 1))
limits[0] = normal
eta = np.sqrt(g.loc[bat, "Storage Roundtrip Efficiency"] / 100)
store = read("storage").drop_duplicates("GEN UID").set_index("GEN UID")
Emax = store.loc[ids[bat], "Max Volume GWh"] * 1000
E0 = store.loc[ids[bat], "Initial Volume GWh"] * 1000
Smax = store.loc[ids[csp], "Max Volume GWh"] * 1000


class Model:
    def __init__(self, block=1):
        assert T % block == 0
        self.block = block
        self.n = 0
        ub = []
        lb = []
        ints = []

        def var(shape, upper, lower=0, binary=False):
            n = int(np.prod(shape))
            v = np.arange(self.n, self.n + n).reshape(shape)
            self.n += n
            ub.extend(np.broadcast_to(upper, shape).ravel())
            lb.extend(np.broadcast_to(lower, shape).ravel())
            if binary:
                ints.extend(v.ravel())
            return v

        p = self.p = var((T, 158), avail)
        self.seg = var((T, G - 1, 3), width[:-1])
        r = self.r = var((T, G), np.where(np.isin(units, [thermal[-1], csp]), 0, ramp / 6))
        B = T // block
        u = self.u = var((B, G), 1, binary=True)
        v = self.v = var((B, G), 1)
        w = self.w = var((B, G), 1)
        ch = self.ch = var(T, 50)
        soc = self.soc = var(T, Emax)
        solar = self.solar = var(T, Smax)
        spill = self.spill = var(T, sun)
        mode = var(T, 1, binary=True)
        self.bounds = Bounds(lb, ub)
        self.integer = np.zeros(self.n)
        self.integer[ints] = 1
        self.rows = []

        def row(low, high, *pairs):
            j, a = zip(*pairs)
            self.rows.append((j, a, low, high))

        inf = np.inf
        for h in range(B):
            for j in range(G):
                init = int(j < G - 1) if h == 0 else 0
                row(
                    init,
                    init,
                    (u[h, j], 1),
                    (v[h, j], -1),
                    (w[h, j], 1),
                    *([(u[h - 1, j], -1)] if h else []),
                )
                row(
                    -inf,
                    0,
                    (u[h, j], -1),
                    *((i, 1) for i in v[max(0, h - (up[j] - 1) // block) : h + 1, j]),
                )
                row(
                    -inf,
                    1,
                    (u[h, j], 1),
                    *((i, 1) for i in w[max(0, h - (down[j] - 1) // block) : h + 1, j]),
                )
        for t in range(T):
            h = t // block
            D = load[t].sum()
            row(D, D, (ch[t], -1), *zip(p[t], np.ones(158)))
            for n in islands:
                row(load[t, n], load[t, n], *((p[t, j], 1) for j in np.where(M[:, n])[0]))
            for a in range(3):
                row(reserve[t, a], inf, *((i, 1) for i in r[t, area == a]))
            for j, i in enumerate(units):
                row(0, inf, (p[t, i], 1), (u[h, j], -lo[j]))
                row(-inf, 0, (p[t, i], 1), (r[t, j], 1), (u[h, j], -hi[j]))
                if j < G - 1:
                    row(0, 0, (p[t, i], 1), (u[h, j], -lo[j]), *((q, -1) for q in self.seg[t, j]))
                if ramp[j] < hi[j]:
                    if t:
                        row(-ramp[j], ramp[j], (p[t, i], 1), (p[t - 1, i], -1))
                    else:
                        initial = g.loc[i, "MW Inj"]
                        row(initial - ramp[j], initial + ramp[j], (p[t, i], 1))
            row(-inf, 50, (ch[t], 1), (mode[t], 50))
            row(-inf, 0, (p[t, bat], 1), (mode[t], -50))
            a = E0 if not t else 0
            row(
                a,
                a,
                (soc[t], 1),
                (ch[t], -eta),
                (p[t, bat], 1 / eta),
                *([(soc[t - 1], -1)] if t else []),
            )
            row(
                sun[t],
                sun[t],
                (solar[t], 1),
                (spill[t], 1),
                (p[t, csp], 1),
                *([(solar[t - 1], -1)] if t else []),
            )
        row(E0, E0, (soc[-1], 1))
        self.cuts = set()

    def objective(self, prices):
        price = np.broadcast_to(prices, (T,))
        f = fuel + price[:, None] * carbon
        c = np.zeros(self.n)
        c[self.p[:, units]] = field("VOM")
        c[self.seg] = hr[:-1] * f[:, :-1, None]
        c[self.u] = (heat0 * f).reshape(-1, self.block, G).sum(1)
        c[self.v] = startheat * f[:: self.block] + field("Non Fuel Start Cost $")
        c[self.w] = field("Non Fuel Shutdown Cost $")
        return c

    def solve(self, prices, gap=0.01, seconds=90):
        start = perf_counter()
        for step in range(15):
            ii = []
            jj = []
            vv = []
            lb = []
            ub = []
            for i, (j, a, low, high) in enumerate(self.rows):
                ii.extend([i] * len(j))
                jj.extend(j)
                vv.extend(a)
                lb.append(low)
                ub.append(high)
            mat = coo_matrix((vv, (ii, jj)), shape=(len(lb), self.n)).tocsc()
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Unrecognized options detected.*threads.*"
                )
                sol = milp(
                    self.objective(prices),
                    integrality=self.integer,
                    bounds=self.bounds,
                    constraints=LinearConstraint(mat, lb, ub),
                    options={
                        "mip_rel_gap": gap,
                        "time_limit": seconds,
                        "threads": 1,
                        "parallel": False,
                    },
                )
            if sol.x is None:
                raise RuntimeError(sol.message)
            x = sol.x
            p = x[self.p].copy()
            p[:, bat] -= x[self.ch]
            inj = p @ M - load
            F = (inj @ H.reshape(-1, 73).T).reshape(T, 121, 120)
            bad = np.argwhere(abs(F) > limits + 1e-5)
            if not len(bad):
                return dict(
                    p=p,
                    u=np.repeat(x[self.u].round(), self.block, axis=0),
                    soc=x[self.soc],
                    solar=x[self.solar],
                    spill=x[self.spill],
                    reserve=x[self.r],
                    cost=self.objective(0) @ x,
                    co2=(self.objective(1) - self.objective(0)) @ x,
                    gap=sol.mip_gap,
                    status=sol.status,
                    peak=(abs(F) / limits).max(),
                    rounds=step + 1,
                    cuts=len(self.cuts),
                    seconds=perf_counter() - start,
                )
            # Add strongest violated topology per hour and monitored branch.
            for t, m in np.unique(bad[:, [0, 2]], axis=0):
                k = np.argmax(abs(F[t, :, m]) - limits[:, m])
                if (t, k, m) in self.cuts:
                    raise RuntimeError("constraint tolerance")
                self.cuts.add((t, k, m))
                h = H[k, m]
                shift = h @ load[t]
                self.rows.append(
                    (
                        np.r_[self.p[t], self.ch[t]],
                        np.r_[M @ h, -M[bat] @ h],
                        shift - limits[k, m],
                        shift + limits[k, m],
                    )
                )
        raise RuntimeError("round limit")


def verify(z):
    p, u, r, soc, solar, spill = [z[k] for k in ["p", "u", "reserve", "soc", "solar", "spill"]]
    err = {}

    def check(k, a):
        m = float(np.max(a))
        if not np.isfinite(m) or m > 1e-4:
            raise ValueError((k, m))
        err[k] = max(0.0, m, err.get(k, 0))

    q = p[:, units]
    init = (field("MW Inj") > 0).astype(float)
    check("binary", np.minimum(abs(u), abs(u - 1)))
    du = np.diff(u, axis=0, prepend=init[None, :])
    for t, j in np.argwhere(abs(du) > 0.5):
        d = up[j] if du[t, j] > 0 else down[j]
        check("duration", abs(u[t : t + d, j] - u[t, j]))
    check("ramp", abs(np.diff(q, axis=0, prepend=field("MW Inj")[None, :])) - ramp)
    check("min", u * lo - q)
    check("max", q + r - u * hi)
    check("reserve", -r)
    check("reserve", r - ramp / 6)
    check("reserve", r[:, -2:])
    for a in range(3):
        check("reserve", reserve[:, a] - r[:, area == a].sum(1))
    check("available", p - avail)
    check("positive", -np.delete(p, bat, axis=1))
    check("battery", abs(p[:, bat]) - 50)
    check(
        "battery",
        abs(
            np.diff(soc, prepend=E0)
            + np.maximum(p[:, bat], 0) / eta
            + np.minimum(p[:, bat], 0) * eta
        ),
    )
    check("battery", np.r_[-soc, soc - Emax, abs(soc[-1] - E0)])
    check(
        "csp",
        np.r_[
            -solar,
            solar - Smax,
            -spill,
            spill - sun,
            abs(np.diff(solar, prepend=0) + spill + p[:, csp] - sun),
        ],
    )
    # Recover segment usage directly from dispatched power
    remaining = np.maximum(0, q - u * lo)
    heat = u * heat0 + np.maximum(du, 0) * startheat
    for j in range(3):
        s = np.minimum(remaining, width[:, j])
        heat += hr[:, j] * s
        remaining -= s
    cost = (
        heat * fuel
        + q * field("VOM")
        + np.maximum(du, 0) * field("Non Fuel Start Cost $")
        + np.maximum(-du, 0) * field("Non Fuel Shutdown Cost $")
    ).sum(1)
    co2 = heat @ carbon
    check("cost", abs(cost.sum() - z["cost"]))
    check("co2", abs(co2.sum() - z["co2"]))
    inj = p @ M - load
    check("balance", abs(inj.sum(1)))
    peaks = []
    for k in range(-1, len(l)):
        B = A * y[:, None]
        if k >= 0:
            B[k] = 0
        J = A.T @ B
        refs = [0]
        if k in bridges:
            n = islands[bridges.index(k)]
            check("island", abs(inj[:, n]))
            refs.append(n)
        ix = np.delete(np.arange(73), refs)
        theta = np.zeros_like(inj)
        theta[:, ix] = np.linalg.solve(J[np.ix_(ix, ix)], inj[:, ix].T).T
        flows = theta @ B.T
        check("kcl", abs(flows @ A - inj))
        lim = normal if k < 0 else emergency
        check("line", abs(flows) - lim)
        peaks.append((abs(flows) / lim).max(1))
    peak = np.max(peaks, axis=0)
    check("loading", abs(peak.max() - z["peak"]))
    return err, cost, co2, peak, du
