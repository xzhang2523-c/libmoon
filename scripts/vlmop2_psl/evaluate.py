"""Re-evaluate the trained networks and recompute all nine Table 7 metrics."""

import argparse
import csv
import importlib.metadata as pkg
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

from libmoon.metrics.metrics import compute_indicators
from libmoon.model.simple import SimplePSLModel
from libmoon.problem.synthetic.vlmop import VLMOP2

from . import DEFAULT_OUTPUT, EPS, LR, METHODS, SEEDS, B, D, N, T

NAMES = ["lmin", "soft_lmin", "Spacing", "Sparsity", "HV", "IP", "Cross Angle", "PBI", "Span"]
KEYS = [
    "lmin",
    "soft_lmin",
    "spacing",
    "sparsity",
    "hv",
    "inner_product",
    "cross_angle",
    "pbi",
    "span",
]
# Rounded LibMOON Table 7 means are used only by comparison.csv.
# See academic/vlmop2-psl.md for provenance.
REFERENCE = {
    "COSMOS": [0.045, -0.127, 1.560, 0.525, 0.318, 0.752, 0.950, 0.995, 0.907],
    "Agg-LS": [0.000, -0.258, 0.115, 13.245, 0.045, 0.239, 70.541, 4.811, 0.982],
    "Agg-Tche": [0.047, -0.121, 1.476, 0.579, 0.319, 0.383, 51.558, 3.775, 0.955],
    "SmoothTche": [0.000, -0.187, 6.711, 1.060, 0.302, 0.300, 60.386, 4.169, 0.982],
    "EPO": [0.050, -0.120, 1.332, 0.583, 0.319, 0.756, 0.388, 0.952, 0.961],
    "PMGDA": [0.047, -0.121, 1.446, 0.580, 0.319, 0.756, 0.215, 0.939, 0.958],
}


def independent(y, p):
    d = np.linalg.norm(y[:, None] - y[None, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    front = np.array([v for v in y if not np.any(np.all(y <= v, axis=1) & np.any(y < v, axis=1))])
    front = front[np.argsort(front[:, 0])]
    sparse = np.square(np.diff(front, axis=0)).sum() / max(len(front) - 1, 1)
    hv = np.diff(np.r_[front[:, 0], 1.0]) @ (1.0 - front[:, 1])
    dot = (y * p).sum(1)
    cross = np.abs(y[:, 0] * p[:, 1] - y[:, 1] * p[:, 0])
    return np.array(
        [
            d.min(),
            -np.log(np.exp(-20 * d).sum()) / 20,
            100 * d.min(1).std(),
            100 * sparse,
            hv,
            dot.mean(),
            np.degrees(np.arctan2(cross, dot)).mean(),
            ((dot + 5 * cross) / np.linalg.norm(p, axis=1)).mean(),
            (y.max(0) - y.min(0)).min(),
        ]
    )


def save(name, header, rows):
    with name.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)


def evaluate(output, *, steps=T):
    """Reload all 30 final models and verify predictions before writing any table."""
    if not __debug__:
        raise RuntimeError("Run evaluation without -O to preserve consistency checks.")

    task = VLMOP2(n_var=D)
    model = SimplePSLModel(task).eval()
    points = []
    raw = []
    summary = []
    delta = []
    errors = []
    objerr = []
    checks = {}
    initial = {i: set() for i in SEEDS}
    u = np.linspace(EPS, 1.0 - EPS, N)
    pref = np.stack([u, 1 - u], axis=1).astype(np.float32)
    for name in METHODS:
        scores = []
        for seed in SEEDS:
            src = output / "runs" / f"{name}-{seed}"
            data = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
            assert (
                data["method"],
                data["seed"],
                data["n_var"],
                data["batch"],
                data["epochs"],
                data["lr"],
                data["n_eval"],
                data["clip_eps"],
            ) == (name, seed, D, B, steps, LR, N, EPS), src
            initial[seed].add(data["start_sha256"])
            hist = data["details"]
            if name in ("PMGDA", "EPO"):
                assert (
                    hist["batches"] == steps
                    and hist["examples"] == steps * B
                    and 0 <= hist["count"] <= steps * B
                )
                assert hist["reference_checks"] > 0
                if steps == T:
                    assert 0 < hist["count"] < steps * B
                chk = checks.setdefault(
                    name, dict(cases=0, max_abs_direction_error=0.0, max_abs_weight_error=0.0)
                )
                chk["cases"] += hist["reference_checks"]
                for k in ["max_abs_direction_error", "max_abs_weight_error"]:
                    chk[k] = max(chk[k], hist[k])
            with np.load(src.with_suffix(".npz")) as z:
                p, x, y, loss = [z[k] for k in ("prefs", "x", "y", "loss")]
            np.testing.assert_array_equal(pref, p)
            assert (
                x.shape == (N, D)
                and y.shape == (N, 2)
                and len(loss) == steps
                and np.isfinite(loss).all()
            )
            assert np.all(abs(x) <= 1.0) and np.all((y >= 0) & (y <= 1.0))
            model.load_state_dict(
                torch.load(src.with_suffix(".pt"), weights_only=True, map_location="cpu")
            )
            with torch.no_grad():
                decisions = model(torch.from_numpy(pref))
                np.testing.assert_allclose(decisions.numpy(), x, rtol=0.0, atol=1e-6)
                np.testing.assert_allclose(task.evaluate(decisions).numpy(), y, rtol=0.0, atol=1e-6)
            p, x, y = [v.astype(float) for v in (p, x, y)]
            computed = -np.expm1(
                -np.square(x[:, None, :] - np.array([1.0, -1.0])[None, :, None] / np.sqrt(D)).sum(2)
            )
            objerr.append(float(abs(computed - y).max()))
            np.testing.assert_allclose(y, computed, rtol=0, atol=5e-7)
            metrics = compute_indicators(y, p, ref_point=[1.0, 1.0])
            row = np.array([metrics[k] for k in KEYS])
            np.testing.assert_allclose(
                row, [data["metrics"][k] for k in KEYS], rtol=1e-11, atol=1e-10
            )
            other = independent(y, p)
            np.testing.assert_allclose(row, other, rtol=1e-8, atol=1e-7)
            errors.append(abs(row - other))
            scores.append(row)
            raw.append([name, seed, *row])
            for i in range(N):
                points.append([name, seed, i + 1, *p[i], *y[i], *x[i]])
        mean = np.mean(scores, axis=0)
        std = np.std(scores, axis=0, ddof=0)
        summary.append([name, *np.column_stack((mean, std)).ravel()])
        for k, metric in enumerate(NAMES):
            ref = REFERENCE[name][k]
            delta.append([name, metric, mean[k], std[k], ref, mean[k] - ref])
        print(name, mean.round(6), std.round(6))
    assert len(raw) == 30 and len(points) == 600 and all(len(v) == 1 for v in initial.values())
    assert len(set.union(*initial.values())) == len(SEEDS)
    save(
        output / "Table7.csv",
        ["Method"] + [n + "_" + s for n in NAMES for s in ("mean", "std")],
        summary,
    )
    save(output / "by_seed.csv", ["Method", "Seed", *NAMES], raw)
    save(
        output / "predictions.csv",
        ["Method", "Seed", "Index", "p1", "p2", "f1", "f2"] + ["x" + str(i + 1) for i in range(D)],
        points,
    )
    save(
        output / "comparison.csv",
        ["Method", "Metric", "RunMean", "RunStd", "ReferenceMean", "RunMinusReference"],
        delta,
    )
    ver = dict(
        steps=steps,
        runs=len(raw),
        models_reloaded=len(raw),
        predictions=len(points),
        metric_checks=len(errors) * len(NAMES),
        batch_core_checks=checks,
        max_abs_objective_error=max(objerr),
        max_abs_metric_error=dict(zip(NAMES, np.max(errors, axis=0))),
        python=platform.python_version(),
        packages={
            k: pkg.version(k)
            for k in ["torch", "numpy", "scipy", "pymoo", "cvxpy", "cvxopt", "matplotlib"]
        },
    )
    root = Path(__file__).resolve().parents[2]
    if (root / ".git").exists():
        ver["evaluation_checkout"] = (
            subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"]).decode().strip()
        )
    (output / "verification.json").write_text(
        json.dumps(ver, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("Verified", len(raw), "models.", checks)
    return ver


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    torch.set_num_threads(1)
    evaluate(parser.parse_args().output)
