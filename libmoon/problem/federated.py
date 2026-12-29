"""Federated multi-objective image benchmarks based on Zhou et al. (ICML 2026)."""

from numbers import Integral

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .federated_data import load_images


# Class counts, input shape, number of clients, local steps, partition.
FMOL_PROBLEMS = {
    "FMOL-MULTIMNIST": ((10, 10), (1, 28, 28), 10, 40, "dirichlet"),
    "FMOL-2MNIST-FMNIST": ((10, 10, 10), (3, 28, 28), 50, 50, "dirichlet"),
    "FMOL-CIFAR100": ((100, 20), (3, 32, 32), 10, 20, "iid"),
    "FMOL-CELEBA": ((2,) * 40, (3, 64, 64), 10, 20, "dirichlet"),
}


class _SharedCNN(nn.Module):
    def __init__(self, name, classes, channels):
        super().__init__()
        layers = []
        vgg = name == "FMOL-CIFAR100"
        widths = (16, 32, 64) if vgg else (8, 16, 32) if len(classes) == 40 else (8, 16)
        for width in widths:
            for _ in range(2 if vgg else 1):
                layers.append(nn.Conv2d(channels, width, 3, padding=1))
                if vgg:
                    layers.append(nn.GroupNorm(4, width))
                layers.append(nn.ReLU())
                channels = width
            layers.append(nn.MaxPool2d(2))
        layers.extend([nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                       nn.Linear(channels * 16, 64), nn.ReLU()])
        self.encoder = nn.Sequential(*layers)
        self.heads = nn.ModuleList(nn.Linear(64, count) for count in classes)

    def forward(self, x):
        features = self.encoder(x)
        return [head(features) for head in self.heads]


def positive_int(value, name):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class FederatedProblem:
    """One loss per task, each averaged uniformly over participating clients.

    A benchmark describes a training protocol. Use load_data and partition on
    the training split, then pass any compatible multi-head model to losses.
    """

    def __init__(self, name, *, seed=0, clients=None, partition=None, alpha=0.2):
        self.problem_name = name
        self.classes, self.shape, count, self.local_steps, mode = FMOL_PROBLEMS[name]
        self.n_obj = len(self.classes)
        self.clients = positive_int(count if clients is None else clients, "clients")
        self.mode = mode if partition is None else partition
        if self.mode not in ("iid", "dirichlet") or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Use iid or dirichlet and a positive finite alpha")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63:
            raise ValueError("Expected an integer seed in [0, 2**63)")
        self.alpha, self.seed = float(alpha), int(seed)

    def load_data(self, root, split="train"):
        """Read local files. No test rows are used to construct training examples."""
        return load_images(self, root, split)

    def build_model(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            return _SharedCNN(self.problem_name, self.classes, self.shape[0])

    def partition(self, targets):
        """Return disjoint training indices. Dirichlet skew uses the first task."""
        y = np.asarray(targets)
        if y.ndim != 2 or y.shape[1] != self.n_obj or len(y) < self.clients:
            raise ValueError("Expected one column per task and at least one row per client")
        rng = np.random.default_rng(self.seed)
        if self.mode == "iid":
            return tuple(np.array_split(rng.permutation(len(y)), self.clients))
        shards = [[] for _ in range(self.clients)]
        for label in np.unique(y[:, 0]):
            ids = rng.permutation(np.flatnonzero(y[:, 0] == label))
            masses = rng.dirichlet(np.full(self.clients, self.alpha))
            counts = rng.multinomial(len(ids), masses)
            for shard, block in zip(shards, np.split(ids, counts.cumsum()[:-1])):
                shard.extend(block.tolist())
        for shard in shards:
            if not shard:
                donor = max(shards, key=len)
                shard.append(donor.pop(int(rng.integers(len(donor)))))
        return tuple(rng.permutation(shard) for shard in shards)

    def losses(self, model, images, labels):
        """Return a differentiable vector of per-task mean cross-entropies."""
        logits = model(images)
        if len(logits) != self.n_obj or labels.shape != (len(images), self.n_obj):
            raise ValueError("Expected one model head and one target column per task")
        return torch.stack([F.cross_entropy(output, labels[:, j])
                            for j, output in enumerate(logits)])

    @torch.no_grad()
    def evaluate(self, model, dataset, batch_size=128):
        """Report sample means on a held-out split, in task order."""
        if not len(dataset):
            raise ValueError("Empty evaluation split")
        device = next(model.parameters()).device
        loss = torch.zeros(self.n_obj, dtype=torch.float64)
        correct = torch.zeros(self.n_obj, dtype=torch.long)
        training = model.training
        model.eval()
        try:
            for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                   generator=torch.Generator().manual_seed(self.seed)):
                y = y.to(device)
                for j, out in enumerate(model(x.to(device))):
                    loss[j] += F.cross_entropy(out, y[:, j], reduction="sum").item()
                    correct[j] += (out.argmax(1) == y[:, j]).sum().item()
        finally:
            model.train(training)
        return {"loss": (loss / len(dataset)).tolist(),
                "accuracy": (correct.double() / len(dataset)).tolist()}
