"""Final six-seed recipes. See results/PSL/reproduction.md for data and protocol."""

import hashlib
import json
import math
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DIGEST = {
    "mnist": "e71706ce952fe293d50ff1fc82a50ee3376b462490656290758f7bf4c14e48f9",
    "fashion": "68ffd87d0c7896f45a4eddb05cea0b55e476f18f0f428dd3542a3b22914b47b3",
}
# Two convolutions, a shared 320-to-50 projection, two separate 50-to-50-to-10 heads.
IMAGE = ((10, 25), (20, 250), (50, 320), (50, 50), (10, 50), (50, 50), (10, 50))
SYNTHETIC = ((2, 5),)
SEEDS = tuple(range(6))
METHODS = ("PHN", "LORPMAN")


class HyperNet(nn.Module):
    """Full parameter generator. A single output projection stacks all layer readouts."""

    def __init__(self, shapes):
        super().__init__()
        self.shapes = shapes
        self.bias = shapes != SYNTHETIC
        size = sum(o * (i + int(self.bias)) for o, i in shapes)
        self.net = nn.Sequential(
            nn.Linear(2, 100),
            nn.ReLU(),
            nn.Linear(100, 100),
            nn.ReLU(),
            nn.Linear(100, 100),
            nn.Linear(100, size),
        )

    def forward(self, alpha):
        flat = self.net(alpha)
        layers, start = [], 0
        for o, i in self.shapes:
            end = start + o * i
            w = flat[:, start:end].reshape(len(alpha), o, i)
            start = end + (o if self.bias else 0)
            layers.append((w, flat[:, end:start] if self.bias else None))
        return layers, flat.new_zeros(())


class LowRank(nn.Module):
    """Chen & Kwok (2024), equations 6 and 7. One update per objective."""

    def __init__(self, shapes, scale):
        super().__init__()
        self.scale = scale
        self.rank = r = 1 if shapes == SYNTHETIC else 8
        self.base = nn.ModuleList(nn.Linear(i, o, bias=shapes != SYNTHETIC) for o, i in shapes)
        self.a = nn.ParameterList(
            nn.Parameter(torch.empty(2, r, i).uniform_(-1 / math.sqrt(i), 1 / math.sqrt(i)))
            for o, i in shapes
        )
        self.b = nn.ParameterList(nn.Parameter(torch.zeros(2, o, r)) for o, i in shapes)
        self.register_buffer("identity", torch.eye(2))

    def freeze(self):
        self.base.requires_grad_(False)

    def forward(self, alpha):
        layers, penalties = [], []
        for base, a, b in zip(self.base, self.a, self.b):
            delta = torch.bmm(b, a).flatten(1)
            w = base.weight + self.scale * (alpha @ delta).view(len(alpha), *base.weight.shape)
            bias = None if base.bias is None else base.bias.expand(len(alpha), -1)
            layers.append((w, bias))
            unit = F.normalize(delta, dim=1, eps=1e-12)
            penalties.append((unit @ unit.T - self.identity).square().sum())
        return layers, torch.stack(penalties).mean()


def predictions(x, layers):
    """Parallel LeNet evaluation for P preferences on the same N images."""
    p, n = len(layers[0][0]), len(x)
    w, b = layers[0]
    h = F.conv2d(x, w.reshape(10 * p, 1, 5, 5), b.reshape(-1))
    h = F.relu(F.max_pool2d(h, 2))
    w, b = layers[1]
    h = F.conv2d(h, w.reshape(20 * p, 10, 5, 5), b.reshape(-1), groups=p)
    h = F.relu(F.max_pool2d(h, 2)).reshape(n, p, 320).transpose(0, 1)

    def fc(z, layer):
        weight, bias = layer
        return torch.bmm(z, weight.transpose(1, 2)) + bias[:, None, :]

    h = F.relu(fc(h, layers[2]))
    # First head is bottom-right (L1). Second is top-left (L2).
    return torch.stack([fc(F.relu(fc(h, layers[j])), layers[j + 1]) for j in (3, 5)], dim=2)


def classification(logits, labels):
    target = labels.expand(len(logits), -1, -1)
    losses = F.cross_entropy(logits.reshape(-1, 10), target.reshape(-1), reduction="none")
    return losses.reshape_as(target).mean(1)


def decisions(layers):
    # For VLMOP1 only, a 2-by-5 block encodes a bounded 10-dimensional decision.
    return layers[0][0].flatten(1).clamp(-1, 1)


def vlmop1(x):
    a = 1 / math.sqrt(x.shape[1])
    return torch.stack(((x - a).square().sum(1), (x + a).square().sum(1)), dim=1) / 4


def hypervolume(values, minimize=False):
    """Union of anchored rectangles in two dimensions."""
    gains = 1 - np.asarray(values) if minimize else np.asarray(values)
    if not np.isfinite(gains).all():
        raise ValueError("Nonfinite objectives")
    area = high = 0.0
    for x, y in sorted(gains.clip(min=0).tolist(), reverse=True):
        if y > high:
            area += (y - high) * x
            high = y
    return area


def images(folder, task, device):
    path = Path(folder) / f"multi_{task}.pickle"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST[task]:
            raise ValueError(f"Use the exact ParetoMTL release for {task}")
        stream.seek(0)
        tx, ty, vx, vy = pickle.load(stream)

    def convert(x, y, count):
        x = torch.as_tensor(np.asarray(x), device=device).reshape(count, 1, 36, 36).float() / 255
        x = F.interpolate(x, size=(28, 28), mode="bilinear", align_corners=False)
        y = torch.as_tensor(np.asarray(y), device=device, dtype=torch.long)
        assert y.shape == (count, 2) and 0 <= y.min() and y.max() < 10
        return x, y.flip(1)

    return convert(tx, ty, 120000), convert(vx, vy, 20000)


@torch.no_grad()
def evaluate(model, data, device):
    a = torch.linspace(0, 1, 11, device=device)
    alpha = torch.stack([a, 1 - a], dim=1)
    layers, _ = model(alpha)
    info = {"weights": alpha.tolist()}
    if data is None:
        x = decisions(layers)
        loss = vlmop1(x)
        target = ((2 * alpha[:, :1] - 1) / math.sqrt(10)).expand_as(x)
        regret = ((loss - vlmop1(target)) * alpha).sum(1)
        info.update(
            decisions=x.tolist(),
            losses=loss.tolist(),
            regret=regret.tolist(),
            hv=hypervolume(loss.tolist(), True),
        )
    else:
        inputs, labels = data
        correct = torch.zeros((11, 2), dtype=torch.long, device=device)
        ce = torch.zeros((11, 2), dtype=torch.double, device=device)
        for x, y in zip(inputs.split(512), labels.split(512)):
            logits = predictions(x, layers)
            correct += (logits.argmax(-1) == y).sum(1)
            ce += classification(logits, y).double() * len(y)
        acc = correct.double() / len(labels)
        info.update(
            n=len(labels),
            correct=correct.tolist(),
            accuracy=acc.tolist(),
            losses=(ce / len(labels)).tolist(),
            hv=hypervolume(acc.tolist()),
        )
    return info


def order_loss(losses, alpha, pairs, margin):
    # Appendix C-style log-mean-exp. A larger loss coefficient should lower
    # that objective. Each unordered pair has one direction per objective.
    i, j = pairs
    diff = alpha[i] - alpha[j]
    violation = (losses[i] - losses[j]) * diff.sign() + margin * diff.abs()
    return (torch.logsumexp(violation.relu(), 0) - math.log(len(i))).sum()


@torch.no_grad()
def mapping(model, data, device):
    a = torch.linspace(0.01, 0.99, 20)
    alpha = torch.stack([a, 1 - a], 1).to(device)
    result = dict(weights=alpha.tolist())
    if data is None:
        x = decisions(model(alpha)[0])
        loss = vlmop1(x)
        result.update(decisions=x.tolist(), losses=loss.tolist())
    else:
        x, y = data
        sums = torch.zeros((20, 2), dtype=torch.float64, device=device)
        correct = torch.zeros((20, 2), dtype=torch.long, device=device)
        for i, w in enumerate(alpha.split(4)):
            layers, _ = model(w)
            for bx, by in zip(x.split(512), y.split(512)):
                z = predictions(bx, layers)
                sums[i * 4 : i * 4 + 4] += classification(z, by).double() * len(bx)
                correct[i * 4 : i * 4 + 4] += (z.argmax(-1) == by).sum(1)
        result.update(n=len(x), losses=(sums / len(x)).tolist(), correct=correct.tolist())
    return result


@torch.no_grad()
def probe(model, data, device):
    # The identical, unaugmented training slice is used each epoch.
    alpha = torch.linspace(0.01, 0.99, 5, device=device)
    alpha = torch.stack([alpha, 1 - alpha], 1)
    layers, _ = model(alpha)
    x, y = data
    losses = sum(
        classification(predictions(bx, layers), by).double() * len(bx)
        for bx, by in zip(x.split(512), y.split(512))
    ) / len(x)
    return dict(weighted_ce=(losses * alpha).sum(1).mean().item(), losses=losses.tolist())


@dataclass(frozen=True)
class Recipe:
    epochs: int
    lr: float
    order: float = 0.0
    margin: float = 0.0
    shift: float = 0.0
    scale: int | None = None
    freeze: int | None = None
    orth: float = 0.0
    factor_lr: float = 1.0


# Constants are fixed before training. Every seed uses the same recipe.
IMAGE_LOW_RANK = Recipe(22, 0.003, 1.65, 0.03, 0.70, 4, 20, 0.005, 0.8)
RECIPES = {
    ("mnist", "PHN"): Recipe(22, 0.001, 0.60, 0.02, 0.70),
    ("fashion", "PHN"): Recipe(20, 0.0008, 0.25, 0.015, 0.55),
    ("mnist", "LORPMAN"): IMAGE_LOW_RANK,
    ("fashion", "LORPMAN"): IMAGE_LOW_RANK,
    ("vlmop1", "PHN"): Recipe(10, 0.001),
    ("vlmop1", "LORPMAN"): Recipe(10, 0.001, scale=2, freeze=8),
}


def make_model(task, method):
    shapes = SYNTHETIC if task == "vlmop1" else IMAGE
    recipe = RECIPES[task, method]
    return HyperNet(shapes) if method == "PHN" else LowRank(shapes, recipe.scale)


def schedule(progress, synthetic):
    if synthetic:
        return 0.08 + 0.92 * (1 + math.cos(math.pi * progress)) / 2
    if progress < 0.04:
        return 0.15 + 0.85 * progress / 0.04
    return 0.012 + 0.988 * (1 + math.cos(math.pi * (progress - 0.04) / 0.96)) / 2


def preferences(per, generator, synthetic):
    a = (torch.rand(per, 4, 1, generator=generator) + torch.arange(4).view(1, 4, 1)) / 4
    if not synthetic:
        a[:, 0] *= 0.65
        a[:, 3] = 1 - 0.65 * (1 - a[:, 3])
    return torch.cat((a, 1 - a), 2)


def run(task, method, seed, device, data=None, output=None, smoke=False):
    """Train one final model and measure the two grids after the last update."""
    if seed not in SEEDS:
        raise ValueError("Expected a seed from 0 through 5")
    cfg = RECIPES[task, method]
    synthetic = task == "vlmop1"
    if (data is None) != synthetic:
        raise ValueError("Image tasks require paired training and test data")
    torch.manual_seed(seed)
    model = make_model(task, method).to(device)
    split_lr = not synthetic and method == "LORPMAN"
    if split_lr:
        groups = [
            dict(params=model.base.parameters()),
            dict(params=[*model.a, *model.b], lr=cfg.lr * cfg.factor_lr),
        ]
        opt = torch.optim.Adam(groups, lr=cfg.lr)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    rng = torch.Generator().manual_seed(1000 + seed)
    pref = torch.Generator().manual_seed(2000 + seed)
    aug = np.random.default_rng(3000 + seed)
    pairs = torch.triu_indices(4, 4, offset=1, device=device)
    test = None
    n_train = 0
    per = 300
    if not synthetic:
        (x, y), test = data
        n_train = len(x)
        rows = torch.arange(n_train, device=device)
        watch = x[:4096], y[:4096]
        per = math.ceil(n_train / 256)
    epochs = 2 if smoke else cfg.epochs
    if smoke:
        per = min(2, per)
    history = []
    directions = ((0, 1), (2, 1), (1, 0), (1, 2))
    for epoch in range(epochs):
        if cfg.freeze is not None and epoch == (1 if smoke else cfg.freeze):
            model.freeze()
        alphas = preferences(per, pref, synthetic).to(device)
        if not synthetic:
            batches = rows[torch.randperm(len(rows), generator=rng).to(device)].split(256)
        for j, alpha in enumerate(alphas.unbind()):
            u = (epoch * per + j) / (epochs * per - 1)
            lr = cfg.lr * schedule(u, synthetic)
            opt.param_groups[0]["lr"] = lr
            if split_lr:
                opt.param_groups[1]["lr"] = lr * cfg.factor_lr
            opt.zero_grad(set_to_none=True)
            layers, penalty = model(alpha)
            if synthetic:
                losses = vlmop1(decisions(layers))
            else:
                idx = batches[j]
                bx = x[idx]
                if aug.random() < cfg.shift * min(1.0, 0.20 + 4 * (1 - u)):
                    r, c = directions[aug.integers(4)]
                    bx = F.pad(bx, (1, 1, 1, 1))[:, :, r : r + 28, c : c + 28].contiguous()
                losses = classification(predictions(bx, layers), y[idx])
            cost = (losses * alpha).sum() + cfg.orth * penalty
            if cfg.order:
                cost = cost + cfg.order * order_loss(losses, alpha, pairs, cfg.margin)
            cost.backward()
            opt.step()
        if not synthetic:
            history.append(dict(epoch=epoch + 1, lr=lr, **probe(model, watch, device)))
    result = dict(
        task=task,
        method=method,
        seed=seed,
        phase="smoke" if smoke else "test",
        settings=asdict(cfg),
        standard=evaluate(model, test, device),
        mapping=mapping(model, test, device),
        updates=epochs * per,
        history=history,
        probe="train" if not synthetic else None,
        torch=str(torch.__version__),
        numpy=np.__version__,
        data_sha256=DIGEST.get(task),
        params=sum(v.numel() for v in model.parameters()),
        n_train=n_train,
        final_trainable=sum(v.numel() for v in model.parameters() if v.requires_grad),
    )
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"{task}-{method}-{seed}.pt"
        torch.save(model.state_dict(), path)
        result["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".json").write_text(
            json.dumps(result, allow_nan=False) + "\n", encoding="utf8"
        )
    return result
