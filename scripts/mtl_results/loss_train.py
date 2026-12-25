"""Run all ten finite-set solvers for the L1/L2 panels. No sample-level output."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.func import functional_call, stack_module_state
from torch.nn import functional as F

from libmoon.model.fair_model import FullyConnected
from libmoon.model.lenet import MultiLeNet
from libmoon.solver.gradient.methods.gradhv_solver import GradHVCore
from libmoon.util.constant import get_agg_func
from libmoon.util.mtl import get_mtl_prefs

from . import IMAGES, SOURCES
from .loss_directions import direction
from .loss_protocol import (K, LR, PMGDA_GRID, SEED, SOLVERS, TASKS, budget, read_front,
                            select_pmgda, validation_hv)
from .run import TABULAR, MultiMNISTData, checked_source, tabular_splits


def objectives(outputs, labels, group=None):
    """Return one unscaled loss pair per network, with models on axis zero."""
    if group is None:
        # Table 2 uses bottom right first, then upper left. Loader columns are L,R.
        def ce(head, col):
            logits = outputs[head]
            target = labels[:, col].expand(logits.shape[:2])
            return F.cross_entropy(logits.transpose(1, 2), target, reduction="none").mean(1)
        return torch.stack((ce("logits_r", 1), ce("logits_l", 0)), dim=1)
    z = outputs["logits"].squeeze(-1)
    y = labels.to(z).expand_as(z)
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none").mean(1)
    # LibMOON's nonnegative DEO relaxation, c=1. The denominator is all N.
    signed = y * (1 - 2 * group.to(z))
    deo = (signed * z.sigmoid().relu().tanh()).mean(1).abs()
    return torch.stack((bce, deo), dim=1)


def split_data(root, task, device, *, validation=False):
    path = checked_source(root, task)
    if task in IMAGES:
        def load(split):
            d = MultiMNISTData(task, split, root=path, val_size=.1 if validation else 0, split_seed=42)
            return d.X.to(device).div_(255.), d.y.to(device), None
        return load("train"), load("val" if validation else "test")
    if validation:
        options = {} if task == "adult" else {"feature_set": "baseline"}
        splits = [TABULAR[task](split=s, data_root=root, **options) for s in ("train", "val")]
    else:
        splits = tabular_splits(root, task)
    return tuple((d.x.to(device), d.y.to(device), d.s.to(device)) for d in splits)


def make_models(image, dim, device):
    torch.manual_seed(SEED)
    nets = [(MultiLeNet((1, 36, 36), architecture="pmtl_2019") if image
             else FullyConnected((dim,), architecture="M1")).to(device) for _ in range(K)]
    params, buffers = stack_module_state(nets)
    assert not buffers
    shared = sum(p.numel() for name, p in nets[0].named_parameters() if not name.startswith("private_"))

    def call(state, x):
        return functional_call(nets[0], state, (x,))

    return params, torch.vmap(call, in_dims=(0, None)), shared


def assign_gradient(params, losses, method, rays, shared, warmup, pmgda_params):
    weights = list(params.values())
    rows = [torch.autograd.grad(losses[:, k].sum(), weights, retain_graph=k == 0) for k in range(2)]
    jac = torch.stack([torch.cat([g.flatten(1) for g in row], 1) for row in rows], 1)
    grad = direction(method, jac, losses.detach(), rays, shared, warmup, pmgda_params=pmgda_params)
    for p, g in zip(weights, grad.split([p[0].numel() for p in weights], dim=1), strict=True):
        p.grad = g.reshape_as(p).contiguous()


@torch.no_grad()
def evaluate(params, forward, test):
    x, y, s = test
    # Concatenate logits first. An average of absolute minibatch gaps is different.
    chunks = [forward(params, xb) for xb in x.split(512)]
    outputs = {key: torch.cat([c[key] for c in chunks], dim=1).double() for key in chunks[0]}
    result = objectives(outputs, y, s)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite test losses")
    return result.cpu().tolist()


def fit(method, task, train, evaluation, rays, epochs, batch_size, *, pmgda_params=None):
    x, y, s = train
    image = task in IMAGES
    params, forward, shared = make_models(image, x.shape[1], x.device)
    rng = torch.Generator().manual_seed(SEED)
    opt = torch.optim.Adam(list(params.values()), lr=LR, foreach=True)
    agg = get_agg_func(method) if method in ("ls", "pbi", "smtche", "mtche") else None
    hv = GradHVCore(2, shared, task, ref_point=[3., 3.] if image else [1., 1.])
    total = epochs * math.ceil(len(x) / batch_size)
    step = 0
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=rng).to(x.device)
        for idx in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            losses = objectives(forward(params, x[idx]), y[idx], None if s is None else s[idx])
            if agg is not None:
                agg(losses, rays).sum().backward()
            elif method == "hv":
                weights = hv.get_alpha_array(losses.detach()).to(losses)
                (weights * losses).sum().backward()
            else:
                assign_gradient(params, losses, method, rays, shared, step < total // 5, pmgda_params)
            opt.step()
            step += 1
    assert step == total
    return evaluate(params, forward, evaluation)


def tune_pmgda(task, root, device, rays):
    train, validation = split_data(root, task, device, validation=True)
    trials = []
    for tol, sigma in PMGDA_GRID:
        pairs = fit("pmgda", task, train, validation, rays, *budget(task), pmgda_params=(tol, sigma))
        hv = validation_hv(task, pairs)
        trials.append(dict(h_tol=tol, sigma=sigma, validation_losses=pairs, hv=hv))
        print(task, "validation", tol, sigma, "HV", hv, flush=True)
    selected = select_pmgda(task, trials)
    print(task, "selected", selected, flush=True)
    return dict(validation_size=len(validation[0]), selected=selected, trials=trials)


def run(task, root, output, device, reuse=None):
    rays = get_mtl_prefs("compass" if task == "compas" else task, K).to(device)
    tuning = tune_pmgda(task, root, device, rays)
    selected = tuning["selected"]
    train, test = split_data(root, task, device)
    epochs, batch = budget(task)
    config = dict(task=task, sha256=SOURCES[task][1], seed=SEED, epochs=epochs,
                  train=len(train[0]), test=len(test[0]), batch_size=batch, learning_rate=LR,
                  updates=math.ceil(len(train[0]) / batch) * epochs, rays=rays.cpu().tolist(),
                  torch=str(torch.__version__), device=str(device))
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{task}.json"
    if reuse is not None:
        if reuse.resolve() == output.resolve():
            raise ValueError("Use a separate directory for the new run")
        baseline = json.loads((reuse / path.name).read_text(encoding="utf-8"))
        if any(baseline[key] != value for key, value in config.items()):
            raise ValueError(f"Baseline protocol mismatch for {task}")
    config["pmgda"] = tuning
    losses = {}
    print(task, config["updates"], "updates per solver", flush=True)
    for method in SOLVERS:
        start = time.monotonic()
        if method == "pmgda":
            losses[method] = fit(method, task, train, test, rays, epochs, batch,
                                 pmgda_params=(selected["h_tol"], selected["sigma"]))
        elif reuse is not None:
            losses[method] = baseline["losses"][method]
        else:
            losses[method] = fit(method, task, train, test, rays, epochs, batch)
        print(task, method, round(time.monotonic() - start, 2), "s",
              [(round(min(v), 5), round(max(v), 5)) for v in zip(*losses[method])], flush=True)
        path.write_text(json.dumps(dict(**config, losses=losses), indent=2, allow_nan=False) + "\n",
                        encoding="utf-8", newline="\n")
    read_front(output, task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-baselines", type=Path, help="Reuse the other nine solvers from matching JSONs")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for name in args.tasks:
        run(name, args.data, args.output, torch.device(args.device), args.reuse_baselines)
