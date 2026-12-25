"""Verify raw runs and export only the final six-seed results."""

import csv
import hashlib
import json
import math
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .train import DIGEST, METHODS, RECIPES, SEEDS, hypervolume, make_model, schedule

TASKS = ("mnist", "fashion", "vlmop1")
NAMES = ("MultiMNIST", "Multi-Fashion-MNIST", "VLMOP1")


def save(path, data):
    with Path(path).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def grid(weights, dense):
    w = np.linspace(0.01, 0.99, 20) if dense else np.linspace(0, 1, 11)
    if np.shape(weights) != (len(w), 2) or not np.allclose(
        weights, np.c_[w, 1 - w], atol=1e-7, rtol=0
    ):
        raise ValueError("Unexpected preference grid or order")


def observations(record, dense, synthetic):
    grid(record["weights"], dense)
    y = np.array(record["losses"])
    if y.shape != np.shape(record["weights"]) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid loss pair")
    if synthetic:
        x = np.array(record["decisions"])
        if x.shape != (len(y), 10) or (abs(x) > 1).any():
            raise ValueError("Invalid VLMOP1 decisions")
        target = 1 / math.sqrt(10)
        np.testing.assert_allclose(
            y,
            np.stack([((x - v) ** 2).sum(1) / 4 for v in (target, -target)], 1),
            atol=4e-7,
            rtol=0,
        )
    else:
        counts = np.array(record["correct"])
        if (
            record["n"] != 20000
            or counts.shape != y.shape
            or not np.issubdtype(counts.dtype, np.integer)
            or (counts < 0).any()
            or (counts > 20000).any()
        ):
            raise ValueError("Invalid paired test counts")
        if not dense:
            np.testing.assert_allclose(record["accuracy"], counts / 20000, rtol=0, atol=2e-16)


def export(root, output):
    """Export a complete set of raw JSON records and validate each checkpoint digest."""
    output.mkdir(exist_ok=True, parents=True)
    mapping, points, by_seed, summary, traces = [], [], [], [], []
    digests = set()
    for t, m in product(TASKS, METHODS):
        synthetic = t == "vlmop1"
        cfg = RECIPES[t, m]
        per = 300 if synthetic else 469
        with torch.random.fork_rng(devices=[]):
            params = sum(p.numel() for p in make_model(t, m).parameters())
        scores = []
        for seed in SEEDS:
            key = dict(task=t, method=m, seed=seed)
            path = root / f"{t}-{m}-{seed}.json"
            r = json.loads(path.read_text(encoding="utf8"))
            if (
                any(r[k] != v for k, v in key.items())
                or r["phase"] != "test"
                or r["settings"] != asdict(cfg)
                or r["n_train"] != (0 if synthetic else 120000)
                or r["updates"] != per * cfg.epochs
                or r["data_sha256"] != DIGEST.get(t)
                or r["params"] != params
            ):
                raise ValueError(f"Wrong model or training recipe for {path.name}")
            digest = hashlib.sha256(path.with_suffix(".pt").read_bytes()).hexdigest()
            if digest != r["checkpoint_sha256"] or digest in digests:
                raise ValueError(f"Checkpoint mismatch or duplicate for {path.name}")
            digests.add(digest)
            for dense, store in [(True, mapping), (False, points)]:
                obs = r["mapping" if dense else "standard"]
                observations(obs, dense, synthetic)
                for i, ((a, b), (x, y)) in enumerate(zip(obs["weights"], obs["losses"])):
                    item = dict(**key, index=i, alpha1=a, alpha2=b, L1=x, L2=y)
                    if not dense:
                        acc = [None, None] if synthetic else obs["accuracy"][i]
                        item.update(accuracy1=acc[0], accuracy2=acc[1])
                    store.append(item)
            standard = r["standard"]
            hv = hypervolume(standard["losses" if synthetic else "accuracy"], minimize=synthetic)
            np.testing.assert_allclose(hv, standard["hv"], rtol=0, atol=1.0e-10)
            scores.append(hv)
            by_seed.append(
                dict(
                    **key,
                    hv=hv,
                    updates=r["updates"],
                    parameters=params,
                    training_torch=r["torch"],
                    checkpoint_sha256=digest,
                )
            )
            if not synthetic:
                if r["probe"] != "train" or len(r["history"]) != cfg.epochs:
                    raise ValueError("Expected one training measurement per epoch")
                for i, epoch in enumerate(r["history"], 1):
                    w = np.linspace(0.01, 0.99, 5)
                    ce = np.array(epoch["losses"])
                    if (
                        epoch["epoch"] != i
                        or ce.shape != (5, 2)
                        or (ce < 0).any()
                        or not np.isfinite(ce).all()
                    ):
                        raise ValueError("Invalid training measurements")
                    mean = (ce * np.c_[w, 1 - w]).sum(1).mean()
                    np.testing.assert_allclose(mean, epoch["weighted_ce"], atol=1.0e-6, rtol=0)
                    rate = cfg.lr * schedule((i * per - 1) / (cfg.epochs * per - 1), False)
                    np.testing.assert_allclose(rate, epoch["lr"], rtol=1.0e-8, atol=1.0e-12)
                    traces.append(
                        dict(**key, epoch=i, lr=epoch["lr"], weighted_ce=epoch["weighted_ce"])
                    )
        summary.append(
            dict(
                task=t,
                method=m,
                n=len(scores),
                mean_hv=np.mean(scores),
                sd_hv=np.std(scores, ddof=1),
            )
        )
    for name, items in [
        ("mapping", mapping),
        ("points", points),
        ("by-seed", by_seed),
        ("summary", summary),
        ("training", traces),
    ]:
        save(output / (name + ".csv"), items)
