"""Protocol shared by training, figure generation and offline verification."""

import json
import math
from pathlib import Path

from . import IMAGES, SIZES, SOURCES

FRONTS = Path(__file__).resolve().parents[2] / "results" / "mtl" / "losses"
TASKS = ("adult", "credit", "compas", "mnist", "fashion")
SOLVERS = {
    "pmgda": "PMGDA", "ls": "Agg-LS", "pbi": "Agg-PBI",
    "smtche": "SmoothmTche", "mtche": "Agg-mTche", "epo": "EPO",
    "hv": "HVGrad", "mgda": "MGDA-UB", "svgd": "MOO-SVGD", "pmtl": "PMTL",
}
K = 10
SEED = 0
LR = .001
PMGDA_GRID = ((.01, .95), (.01, .5), (.003, .95), (.003, .5))  # h_tol, sigma
VALIDATION = {"adult": 4885, "credit": 3000, "compas": 618, "mnist": 12000, "fashion": 12000}


def budget(task):
    return (3, 512) if task in IMAGES else (10, 256)


def validation_hv(task, pairs):
    """Dominated area for minimization, with the same reference as HVGrad."""
    right = top = 3. if task in IMAGES else 1.
    area = 0.
    for x, y in sorted(pairs):
        if x < right and y < top:
            area += (right - x) * (top - y)
            top = y
    return area


def check_pairs(pairs, name, task):
    if len(pairs) != K or any(len(p) != 2 or any(not math.isfinite(x) or x < 0 for x in p)
                              for p in pairs):
        raise ValueError(f"Invalid {name} coordinates for {task}")


def select_pmgda(task, trials):
    """Keep the first configuration on ties, starting with library defaults."""
    if [(row["h_tol"], row["sigma"]) for row in trials] != list(PMGDA_GRID):
        raise ValueError("Unexpected PMGDA grid")
    for row in trials:
        pairs = row["validation_losses"]
        check_pairs(pairs, "validation", task)
        if not math.isclose(row["hv"], validation_hv(task, pairs), rel_tol=1e-12):
            raise ValueError("Invalid PMGDA validation HV")
    best = max(trials, key=lambda row: row["hv"])
    return dict(h_tol=best["h_tol"], sigma=best["sigma"])


def read_front(directory, task):
    d = json.loads((directory / f"{task}.json").read_text(encoding="utf-8"))
    epochs, batch = budget(task)
    train, test = SIZES[task]
    expected = dict(task=task, seed=SEED, train=train, test=test, epochs=epochs,
                    batch_size=batch, learning_rate=LR, sha256=SOURCES[task][1],
                    updates=epochs * math.ceil(train / batch))
    if any(d[key] != x for key, x in expected.items()) or set(d["losses"]) != set(SOLVERS):
        raise ValueError(f"Wrong protocol or missing solver for {task}")
    for name, pairs in [("rays", d["rays"]), *d["losses"].items()]:
        check_pairs(pairs, name, task)
    tuning = d["pmgda"]
    if (tuning["validation_size"] != VALIDATION[task]
            or tuning["selected"] != select_pmgda(task, tuning["trials"])):
        raise ValueError(f"Incorrect PMGDA selection for {task}")
    slopes = [b / a for a, b in d["rays"] if a > 0 and b > 0 and abs(a + b - 1) < 1e-6]
    if len(slopes) != K or slopes != sorted(set(slopes)):
        raise ValueError("Expected distinct, ordered positive simplex rays")
    return d
