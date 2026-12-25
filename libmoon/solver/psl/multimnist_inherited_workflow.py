"""COSMOS/PBI image PSL using LibMOON's inherited scalarization rules.

This is a common-backbone adaptation, not an author-default reproduction.
Existing image-PSL implementations and checkpoints are left untouched.
"""
from pathlib import Path
import hashlib

import torch
from torch.nn import functional as F

from libmoon.solver.psl.multimnist_workflow import MultiMNISTPSL
from libmoon.util.constant import get_agg_func


def inherited_image_loss(losses, conditions, method):
    """Mean inherited loss for positive-simplex preferences and task losses.

    COSMOS uses the library's ``get_agg_func`` default coefficient 8; PBI uses
    its inherited coefficient 1 and ideal 0. They map the supplied condition
    to a loss-space direction, which is not an LS utility-weight claim.
    """
    if method not in ('cosmos', 'pbi'):
        raise ValueError('Expected cosmos or pbi')
    c = torch.as_tensor(conditions, dtype=losses.dtype, device=losses.device)
    if (losses.ndim != 2 or losses.shape[1] != 2 or c.shape != losses.shape
            or not torch.isfinite(losses).all() or not torch.isfinite(c).all()
            or (c <= 0).any()
            or not torch.allclose(c.sum(1), torch.ones(len(c), device=c.device,
                                                       dtype=c.dtype), atol=1e-6, rtol=0)):
        raise ValueError('Finite N x 2 losses and positive simplex conditions required')
    if method == 'cosmos' and (torch.linalg.vector_norm(losses, dim=1) == 0).any():
        raise ValueError('COSMOS direction is undefined at the zero loss vector')
    result = get_agg_func(method)(losses, c).mean()
    if not torch.isfinite(result):
        raise FloatingPointError('Nonfinite inherited image PSL loss')
    return result


def _adapter_digest():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


class MultiMNISTInheritedPSL(MultiMNISTPSL):
    """A recoverable conditional model with the existing image backbone."""

    def __init__(self, method, seed, **kwargs):
        if method not in ('cosmos', 'pbi'):
            raise ValueError('Expected cosmos or pbi')
        super().__init__('ls', seed, **kwargs)
        self.config['method'] = method
        self.config['condition_semantics'] = 'positive_simplex_loss_direction'
        self.config['inherited_scalarization'] = (
            dict(name='cosmos', coefficient=8., ideal=0.) if method == 'cosmos'
            else dict(name='pbi', coefficient=1., ideal=0.))
        self._bind_execution_contract()

    def train_batch(self, images, labels, *, conditions=None):
        if self.failed or self.inference_only:
            raise RuntimeError('Restore a committed training checkpoint')
        try:
            x = self._images(images)
            y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
            if y.shape != (len(x), 2) or not len(x) or (y < 0).any() or (y > 9).any():
                raise ValueError('N x 2 labels in 0..9 required')
            rays = (self.sample_conditions() if conditions is None
                    else torch.as_tensor(conditions)).to(self.device)
            if rays.ndim != 2 or rays.shape[1] != 2 or not len(rays):
                raise ValueError('Nonempty N x 2 conditions required')
            self.model.train()
            self.target.train()
            self.optimizer.zero_grad(set_to_none=True)
            loss_vectors, scalar = [], 0.
            for ray in rays:
                logits = self.target(x, self.model(ray))
                vector = torch.stack([F.cross_entropy(logits[j], y[:, j]) for j in range(2)])
                loss = inherited_image_loss(vector[None], ray[None], self.config['method']) / len(rays)
                loss.backward()
                scalar += float(loss.detach())
                loss_vectors.append(vector.detach().cpu().tolist())
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
                raise FloatingPointError('Nonfinite image PSL gradient')
            self.optimizer.step()
            if any(not torch.isfinite(p).all() for p in self.model.parameters()):
                raise FloatingPointError('Nonfinite image PSL parameter')
        except Exception:
            self.failed = True
            raise
        self.completed_updates += 1
        self.sample_visits += len(x)
        return dict(updates=self.completed_updates, loss=scalar, task_losses=loss_vectors,
                    conditions=rays.detach().cpu().tolist(), samples=len(x),
                    classifier_sample_forwards=len(x)*len(rays), backward_calls=len(rays))

    def state_dict(self):
        state = super().state_dict()
        state['inherited_image_adapter_sha256'] = _adapter_digest()
        return state

    @classmethod
    def load(cls, path, *, device='cpu', inference_only=False, expected_context=None):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('inherited_image_adapter_sha256') != _adapter_digest():
            raise ValueError('Inherited image PSL adapter source changed')
        return super().load(path, device=device, inference_only=inference_only,
                            expected_context=expected_context)
