"""Pareto Low-Rank Adapters (Dimitriadis et al., ICLR 2025).

Equations 2–3 and Algorithm 1 of https://arxiv.org/abs/2407.08056.
"""

from itertools import combinations
import math
from numbers import Real

import torch
from torch import nn
from torch.func import functional_call


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _simplex(rays):
    if (not torch.isfinite(rays).all() or (rays < 0).any()
            or not torch.allclose(rays.sum(-1), torch.ones_like(rays[..., 0]), atol=1e-6)):
        raise ValueError("Preferences must be finite, nonnegative and sum to one")


def palora_preferences(n_tasks, divisions, progress, *, temperature=1.0, epsilon=0.001,
                       dtype=None, device=None):
    """Anneal a simplex lattice with the paper's exponent progress / temperature.

    The number of rays is C(divisions + n_tasks - 1, n_tasks - 1).
    For two tasks, divisions=4 yields five evenly spaced base preferences.
    """
    if type(n_tasks) is not int or n_tasks < 2 or type(divisions) is not int or divisions < 1:
        raise ValueError("Use integer n_tasks >= 2 and divisions >= 1")
    _positive("temperature", temperature)
    if not 0 <= progress <= 1 or not 0 <= epsilon < 1 / n_tasks:
        raise ValueError("Require progress in [0, 1] and epsilon in [0, 1/n_tasks)")
    dtype = dtype or torch.get_default_dtype()
    if not dtype.is_floating_point:
        raise ValueError("Preferences require a floating dtype")
    # Stars and bars enumerates each composition of divisions exactly once.
    size = divisions + n_tasks - 1
    cuts = torch.tensor([(-1, *c, size) for c in combinations(range(size), n_tasks - 1)],
                        device=device)
    rays = (cuts.diff(dim=1) - 1).to(dtype) / divisions
    if progress == 0:
        return torch.full_like(rays, 1 / n_tasks)
    rays = epsilon + (1 - n_tasks * epsilon) * rays
    # Divide by the row maximum first to avoid an all-zero row for small Q.
    scaled = (rays / rays.amax(dim=1, keepdim=True)).pow(progress / temperature)
    return scaled / scaled.sum(dim=1, keepdim=True)


class _Adapter(nn.Module):
    def __init__(self, weight, tasks, rank):
        super().__init__()
        rows, cols, inner = weight.size(0), weight.size(1), rank
        if weight.ndim == 4:
            # Factor a convolution kernel as a matrix, as in PaLoRA's PaConv2d.
            rows *= weight.size(2)
            cols *= weight.size(3)
            inner *= min(weight.shape[2:])
        self.left = nn.Parameter(weight.new_zeros(tasks, rows, inner))
        self.right = nn.Parameter(weight.new_empty(tasks, inner, cols))
        nn.init.uniform_(self.right, -1 / math.sqrt(cols), 1 / math.sqrt(cols))

    def forward(self, preference):
        return torch.einsum("t,tor,tri->oi", preference, self.left, self.right)


class PaLoRA(nn.Module):
    """Wrap a trainable model with preference-dependent low-rank updates.

    By default all Linear and Conv2d weights are adapted. Pass layer_names
    from model.named_modules() to adapt only the encoder. The shared weights
    and biases keep their original requires_grad flags.
    """

    def __init__(self, model, n_tasks, *, rank=4, alpha=1.0, layer_names=None):
        super().__init__()
        if type(n_tasks) is not int or n_tasks < 2 or type(rank) is not int or rank < 1:
            raise ValueError("Use integer n_tasks >= 2 and rank >= 1")
        _positive("alpha", alpha)
        modules = {k: v for k, v in model.named_modules() if isinstance(v, (nn.Linear, nn.Conv2d))}
        names = list(modules) if layer_names is None else list(layer_names)
        if not names or len(set(names)) != len(names) or not set(names) <= modules.keys():
            raise ValueError("Choose distinct Linear or Conv2d module names")
        if len({id(modules[k].weight) for k in names}) != len(names):
            raise ValueError("Select only one layer per tied weight")
        self.model = model
        self.n_tasks, self.rank, self.alpha = n_tasks, rank, alpha
        self.weight_names = tuple(f"{k}.weight" if k else "weight" for k in names)
        self.adapters = nn.ModuleList(_Adapter(modules[k].weight, n_tasks, rank) for k in names)

    def _ray(self, preference):
        ref = self.adapters[0].left
        ray = torch.as_tensor(preference, device=ref.device, dtype=ref.dtype)
        if ray.shape != (self.n_tasks,):
            raise ValueError(f"Expected a preference vector of length {self.n_tasks}")
        _simplex(ray)
        return ray

    def forward(self, x, preference, *args, **kwargs):
        """Use one preference for the entire input batch without merging weights in place."""
        ray = self._ray(preference)
        weights = {}
        for name, adapter in zip(self.weight_names, self.adapters):
            base = self.model.get_parameter(name)
            update = adapter(ray.to(base)).reshape_as(base)
            weights[name] = base + (self.alpha / self.rank) * update
        return functional_call(self.model, weights, (x, *args), kwargs)

    def training_loss(self, x, targets, loss_fn, preferences):
        """Sum the preference-weighted task losses across rays (Algorithm 1).

        loss_fn(model_output, targets) must return one differentiable scalar
        per task, stacked in a vector of length n_tasks.
        """
        if not isinstance(preferences, torch.Tensor) or preferences.ndim != 2 or len(preferences) == 0:
            raise ValueError("Expected a nonempty matrix of preferences")
        losses = []
        for ray in preferences:
            values = loss_fn(self(x, ray), targets)
            if not isinstance(values, torch.Tensor) or values.shape != (self.n_tasks,):
                raise ValueError("loss_fn must return a vector of per-task losses")
            losses.append(values @ ray.to(values))
        return torch.stack(losses).sum()

    def parameter_groups(self, lr):
        """Use the reference implementation's task-count multiplier for adapters."""
        _positive("lr", lr)
        return [{"params": self.model.parameters(), "lr": lr},
                {"params": self.adapters.parameters(), "lr": lr * self.n_tasks}]
