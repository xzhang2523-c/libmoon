"""Conditioned CIFAR-100 model and author-clipped grouped HV2 update.

The two direction components specify a positive objective-gap ray from the
ideal point. They are not linear scalarization weights. This image model is an
application adapter, not the decision network in the original HVPSL code.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from libmoon.model.cifar100 import CIFAR100MultiHead
from libmoon.model.cifar100_grouped_moo import group_losses
from libmoon.solver.psl.multimnist_preference_workflow import hv2_loss


class CIFAR100ConditionalHV2(CIFAR100MultiHead):
    """Twenty known-task heads with one shared direction-conditioned affine map."""

    def __init__(self, *, architecture=None):
        super().__init__(architecture=architecture)
        width = self.heads[0].in_features
        self.conditioner = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 2 * width))
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def conditioned_logits(self, features, task_ids, direction):
        """Apply one positive objective-gap direction to an image batch."""
        if (direction.shape != (2,) or direction.device != features.device or direction.dtype != features.dtype
                or not torch.isfinite(direction).all() or (direction <= 0).any()):
            raise ValueError('Direction must be a finite positive length-two tensor on the model device')
        if (task_ids.shape != (len(features),) or task_ids.dtype != torch.long
                or task_ids.device != features.device or (task_ids < 0).any()
                or (task_ids >= self.n_tasks).any()):
            raise ValueError('Expected one valid task ID per feature row')
        gain, shift = self.conditioner(direction).chunk(2)
        outputs = torch.stack([head(features * (1 + gain) + shift) for head in self.heads], dim=1)
        return outputs[torch.arange(len(task_ids), device=task_ids.device), task_ids]

    def forward(self, images, task_ids, direction):
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, 32, 32):
            raise ValueError('Expected NCHW 32x32 RGB images')
        return self.conditioned_logits(self.shared(images), task_ids, direction)


def conditional_hv2_update(model, optimizer, images, task_ids, targets, directions, *,
                           ideal=(0., 0.), clip_norm=4.0):
    """Take one grouped HV2 optimizer step and return the executed diagnostics.

    Each input batch must contain every task at least once. Each row of
    ``directions`` is an objective-gap direction used both by the model and
    the radial HV2 loss. The default global gradient clipping norm 4 matches
    the author's ``hv2`` configuration; ``clip_norm=None`` retains the old
    un-clipped application behavior (the author's separate ``hv2noclip``).
    Sampling, optimization and checkpointing remain the caller's responsibility.
    """
    if clip_norm is not None and (isinstance(clip_norm, bool) or not isinstance(clip_norm, (int, float))
                                   or not math.isfinite(clip_norm) or clip_norm <= 0):
        raise ValueError('clip_norm must be a finite positive number or None')
    if (not isinstance(directions, torch.Tensor) or directions.ndim != 2
            or directions.shape[1] != 2 or not len(directions)
            or directions.device != images.device or not torch.isfinite(directions).all()
            or (directions <= 0).any()):
        raise ValueError('Expected nonempty finite positive directions on the image device')
    if (task_ids.shape != (len(images),) or targets.shape != (len(images),)
            or task_ids.dtype != torch.long or targets.dtype != torch.long
            or task_ids.device != images.device or targets.device != images.device):
        raise ValueError('Expected one int64 task ID and target per image on the image device')
    if (task_ids < 0).any() or (task_ids >= 20).any() or (targets < 0).any() or (targets >= 5).any():
        raise ValueError('Task IDs and five-class targets are out of range')
    counts = torch.bincount(task_ids, minlength=20)
    if (counts == 0).any():
        raise ValueError('Each of the twenty tasks must occur in the batch')

    model.train()
    optimizer.zero_grad(set_to_none=True)
    features = model.shared(images)
    grouped = []
    balanced_order = (bool((counts == counts[0]).all()) and
                      torch.equal(task_ids, torch.arange(20, device=task_ids.device).repeat_interleave(counts[0])))
    for direction in directions:
        logits = model.conditioned_logits(features, task_ids, direction)
        per_image = F.cross_entropy(logits, targets, reduction='none')
        if balanced_order:
            # Preserve the established CIFAR runner's reduction and FP32 order.
            task_losses = per_image.reshape(20, -1).mean(1)
        else:
            task_losses = torch.stack([per_image[task_ids == task].mean() for task in range(20)])
        grouped.append(group_losses(task_losses))
    grouped = torch.stack(grouped)
    loss = hv2_loss(grouped, directions, ideal)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite conditional HV2 loss')
    loss.backward()
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters:
        raise RuntimeError('The conditional HV2 loss produced no model gradients')
    if clip_norm is None:
        norm = torch.linalg.vector_norm(torch.stack([p.grad.detach().norm(2) for p in parameters]), 2)
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite conditional HV2 gradient')
    else:
        norm = torch.nn.utils.clip_grad_norm_(parameters, float(clip_norm), error_if_nonfinite=True)
    optimizer.step()
    return {'loss': float(loss.detach()), 'group_losses': grouped.detach().cpu().tolist(),
            'directions': directions.detach().cpu().tolist(),
            'gradient_norm_before_clip': float(norm.detach()), 'clip_norm': clip_norm}
