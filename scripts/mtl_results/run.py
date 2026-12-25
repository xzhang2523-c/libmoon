"""Reproduce the five fixed-budget MTL experiments from local, pinned data."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F

from libmoon.metrics.fairness import binary_fairness_report
from libmoon.model.fair_model import FullyConnected
from libmoon.model.multimnist_training import MultiMNISTTrainer
from libmoon.problem.mtl.loaders.adult_loader import Adult
from libmoon.problem.mtl.loaders.compas_loader import Compas
from libmoon.problem.mtl.loaders.credit_loader import Credit
from libmoon.problem.mtl.loaders.multimnist_loader import MultiMNISTData
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.solver.gradient.methods.core.pcgrad_core import PCGradCore

from . import BATCH, EPOCHS, IMAGE_METHODS, IMAGES, LR, PENALTIES, SEEDS, SOURCES, TABLE_METHODS

TABULAR = {"credit": Credit, "adult": Adult, "compas": Compas}


def checked_source(root, task):
    name, expected = SOURCES[task]
    path = root / name
    if path.suffix == ".csv":
        digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    else:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected SHA-256 for {name}. Check the data source.")
    return path


def image_counts(predictions, labels):
    """Report numbers correct for each head and for the same pair."""
    if predictions.shape != labels.shape or labels.ndim != 2 or labels.shape[1] != 2:
        raise ValueError("Expected two label columns with matching predictions")
    ok = predictions == labels
    return dict(left=int(ok[:, 0].sum()), right=int(ok[:, 1].sum()),
                both=int(ok.all(dim=1).sum()))


@torch.inference_mode()
def evaluate_images(model, test):
    model.eval()
    predictions = []
    for x in test.X.split(BATCH):
        output = model(x.to(next(model.parameters()).device))
        heads = (output["logits_l"], output["logits_r"])
        if not all(torch.isfinite(h).all() for h in heads):
            raise FloatingPointError("Nonfinite image output")
        predictions.append(torch.stack([h.argmax(1) for h in heads], dim=1))
    return image_counts(torch.cat(predictions).cpu(), test.y)


def train_images(method, seed, train, test, epochs, *, device="cpu"):
    trainer = MultiMNISTTrainer(method, seed, device=device, batch_size=BATCH, learning_rate=LR)
    trainer.model.to(memory_format=torch.channels_last)
    for epoch in range(epochs):
        stats = trainer.train_epoch(train)
        print(method, seed, epoch + 1, stats["task_losses"], flush=True)
    return dict(updates=trainer.global_updates, correct=evaluate_images(trainer.model, test))


def tabular_splits(root, task):
    options = {} if task == "adult" else {"feature_set": "baseline"}
    return [TABULAR[task](split=split, data_root=root, **options) for split in ("train", "test")]


def probability_gap(logits, groups):
    """Absolute gap of group means. A single-group batch has no gap estimate."""
    mask = groups.bool()
    if not mask.any() or mask.all():
        return logits.new_zeros(())
    p = logits.sigmoid()
    return (p[mask].mean() - p[~mask].mean()).abs()


def tabular_backward(model, method, bce, gap, pcgrad):
    """The classifier has one head. Both objectives share all parameters."""
    if not gap.requires_grad or method == "bce":
        bce.backward()
    elif method in PENALTIES:
        (bce + PENALTIES[method] * gap).backward()
    else:
        params = tuple(model.parameters())
        first = torch.autograd.grad(bce, params, retain_graph=True)
        second = torch.autograd.grad(gap, params)
        jac = torch.stack([torch.cat([g.reshape(-1) for g in row]) for row in (first, second)])
        if method == "mgda":
            direction = solve_mgda(jac).to(jac) @ jac
        elif method == "pcgrad":
            direction = pcgrad.get_gradient(jac)
        else:
            raise ValueError(f"Unknown method {method}")
        for p, g in zip(params, direction.split([p.numel() for p in params]), strict=True):
            p.grad = g.reshape_as(p)


def train_tabular(method, seed, train, test, epochs):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = FullyConnected((train.x.shape[1],), architecture="M1")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    pcgrad = PCGradCore(seed) if method == "pcgrad" else None
    updates = 0
    for _ in range(epochs):
        for idx in torch.randperm(len(train), generator=rng).split(BATCH):
            opt.zero_grad()
            logits = model(train.x[idx])["logits"].flatten()
            bce = F.binary_cross_entropy_with_logits(logits, train.y[idx].float())
            gap = probability_gap(logits, train.s[idx])
            if not torch.isfinite(bce + gap):
                raise FloatingPointError("Nonfinite training loss")
            tabular_backward(model, method, bce, gap, pcgrad)
            opt.step()
            updates += 1
    model.eval()
    with torch.inference_mode():
        logits = model(test.x)["logits"].flatten()
        report = binary_fairness_report(logits, test.y, test.s, threshold=.5)
        if report["undefined"]:
            raise ValueError(report["undefined"])
        groups = {g: {key: counts[key] for key in ("tp", "fp", "tn", "fn")}
                  for g, counts in report["groups"].items()}
        bce = float(F.binary_cross_entropy_with_logits(logits, test.y.float()))
    return dict(updates=updates, groups=groups, bce=bce)


def run(task, root, output, *, device="cpu", jobs=None):
    path = checked_source(root, task)
    image = task in IMAGES
    torch.set_num_threads(4 if image else 1)
    if image:
        train, test = [MultiMNISTData(task, split, root=path, val_size=0)
                       for split in ("train", "test")]
        train.X.div_(255.)
        test.X.div_(255.)
        methods, epochs = IMAGE_METHODS, EPOCHS["image"]
        if device == "cuda":
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
    else:
        train, test = tabular_splits(root, task)
        methods, epochs = TABLE_METHODS, EPOCHS["tabular"]
    runtime = {p: version(p) for p in ("torch", "numpy", "scikit-learn", "pandas")}
    runtime.update(python=platform.python_version(), cpu_threads=torch.get_num_threads())
    config = dict(task=task, sha256=SOURCES[task][1], train=len(train), test=len(test),
                  epochs=epochs, batch_size=BATCH, learning_rate=LR, runtime=runtime)
    if image and device == "cuda":
        runtime.update(device="cuda", gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    print(task, config, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    runs = []
    if jobs is None:
        jobs = [(s, m) for s in SEEDS for m in methods]
    for seed, method in jobs:
        if image:
            result = train_images(method, seed, train, test, epochs, device=device)
        else:
            result = train_tabular(method, seed, train, test, epochs)
        print(task, method, seed, result, flush=True)
        runs.append(dict(method=method, seed=seed, **result))
    text = json.dumps(dict(**config, runs=runs), indent=2, allow_nan=False)
    (output / f"{task}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--image-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    for name in args.tasks:
        run(name, args.data, args.output, device=args.image_device)
