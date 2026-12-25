"""Shared GroupNorm CNN and task-specific five-class heads; no running BN state."""
import torch
from torch import nn


class CIFAR100MultiHead(nn.Module):
    architecture = 'cifar100_coarse20_gn32_64_128.v1'
    architectures = {
        'cifar100_coarse20_gn16_32_64.v1': (16, 32, 64),
        'cifar100_coarse20_gn32_64_128.v1': (32, 64, 128),
        'cifar100_coarse20_gn64_128_256.v1': (64, 128, 256),
    }

    def __init__(self, *, n_tasks=20, n_classes=5, architecture=None):
        super().__init__()
        if not isinstance(n_tasks, int) or n_tasks < 1 or not isinstance(n_classes, int) or n_classes < 2:
            raise ValueError('Expected positive tasks and at least two classes')
        self.n_tasks, self.n_classes = n_tasks, n_classes
        self.architecture = self.architecture if architecture is None else architecture
        if self.architecture not in self.architectures:
            raise ValueError('Unknown CIFAR capacity architecture')
        widths = self.architectures[self.architecture]
        layers = []; incoming = 3
        for index, channels in enumerate(widths):
            for _ in range(2):
                layers.extend([nn.Conv2d(incoming, channels, 3, padding=1),
                               nn.GroupNorm(8, channels), nn.ReLU()])
                incoming = channels
            if index < 2: layers.append(nn.MaxPool2d(2))
        layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten()])
        self.shared = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(widths[-1], n_classes) for _ in range(n_tasks)])

    def forward(self, x, task_ids):
        """Return local-class logits in input order, routing by known task ID."""
        if x.ndim != 4 or tuple(x.shape[1:]) != (3,32,32): raise ValueError('Expected NCHW 32x32 RGB')
        if (task_ids.dtype != torch.long or task_ids.shape != (len(x),)
                or task_ids.device != x.device or (task_ids < 0).any()
                or (task_ids >= self.n_tasks).any()):
            raise ValueError('One valid int64 task ID per input is required')
        features = self.shared(x)
        output = features.new_zeros((len(x), self.n_classes))
        for task, head in enumerate(self.heads):
            mask = task_ids == task
            if mask.any(): output[mask] = head(features[mask])
        return output
