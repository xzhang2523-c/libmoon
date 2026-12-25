"""FAMO loss/state update, adapted from the author's fixed PyTorch core.

Source: Cranial-XIX/FAMO@0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9,
famo.py. MIT, Copyright 2023 Bo Liu. See third_party/FAMO-LICENSE.txt.
"""
import copy

import torch
from torch.nn import functional as F


class FAMOCore:
    """Log-loss model objective followed by a same-batch task-logit update.

    No task Jacobian is constructed. ``backward`` optionally clips only the
    supplied shared parameters. Call ``update`` with losses recomputed after
    the model optimizer step, before starting another model update.
    """
    core_name = 'FAMOCore'
    method_identity = 'famo_loss_state_shared_clip'
    epsilon = 1e-8

    def __init__(self, n_tasks=2, device='cpu', gamma=.01, w_lr=.025, max_norm=1.0):
        if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks < 1:
            raise ValueError('n_tasks must be a positive integer')
        if not all(torch.isfinite(torch.tensor(v)) for v in (gamma, w_lr, max_norm)):
            raise ValueError('FAMO configuration must be finite')
        if gamma < 0 or w_lr <= 0 or max_norm < 0:
            raise ValueError('FAMO requires gamma/max_norm >= 0 and w_lr > 0')
        self.n_tasks, self.device = n_tasks, torch.device(device)
        self.gamma, self.w_lr, self.max_norm = float(gamma), float(w_lr), float(max_norm)
        self.min_losses = torch.zeros(n_tasks, device=self.device)
        self.w = torch.zeros(n_tasks, device=self.device, requires_grad=True)
        self.w_opt = torch.optim.Adam([self.w], lr=self.w_lr, weight_decay=self.gamma)
        self._previous_loss = None
        self.updates = 0
        self.last_diagnostics = None

    def config(self):
        return dict(n_tasks=self.n_tasks, gamma=self.gamma, w_lr=self.w_lr,
                    max_norm=self.max_norm, epsilon=self.epsilon)

    def _distances(self, losses):
        if (not isinstance(losses, torch.Tensor) or losses.shape != (self.n_tasks,)
                or not losses.is_floating_point() or losses.device != self.device
                or not torch.isfinite(losses).all()):
            raise ValueError('FAMO requires finite task losses on its configured device')
        distances = losses - self.min_losses + self.epsilon
        if not torch.isfinite(distances).all() or (distances <= 0).any():
            raise ValueError('FAMO losses must exceed their lower bounds after epsilon')
        return distances

    def set_min_losses(self, losses):
        if self._previous_loss is not None:
            raise RuntimeError('Finish the pending FAMO update before changing lower bounds')
        values = torch.as_tensor(losses, device=self.device, dtype=self.w.dtype)
        if values.shape != (self.n_tasks,) or not torch.isfinite(values).all():
            raise ValueError('Expected one finite lower bound per FAMO task')
        self.min_losses = values.detach().clone()

    def get_weighted_loss(self, losses):
        if self._previous_loss is not None:
            raise RuntimeError('FAMO needs post-model losses before the next weighted loss')
        distances = self._distances(losses)
        z = F.softmax(self.w, -1)
        c = (z / distances).sum().detach()
        loss = (distances.log() * z / c).sum()
        if not torch.isfinite(loss) or not torch.isfinite(c) or c <= 0:
            raise FloatingPointError('Nonfinite FAMO weighted objective')
        self._previous_loss = losses.detach().clone()
        self.last_diagnostics = dict(task_softmax_before=z.detach().cpu().tolist(),
                                     effective_loss_weights_before=(z / distances / c).detach().cpu().tolist(),
                                     weighted_objective_before=float(loss.detach()))
        return loss

    def backward(self, losses, shared_parameters=None):
        loss = self.get_weighted_loss(losses)
        loss.backward()
        if self.max_norm > 0 and shared_parameters is not None:
            norm = torch.nn.utils.clip_grad_norm_(shared_parameters, self.max_norm)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite FAMO shared gradient norm')
            self.last_diagnostics['shared_preclip_grad_norm'] = float(norm)
        return loss

    def update(self, curr_loss):
        if self._previous_loss is None:
            raise RuntimeError('FAMO update requires a preceding weighted model loss')
        previous = self._distances(self._previous_loss)
        current = self._distances(curr_loss.detach())
        delta = previous.log() - current.log()
        with torch.enable_grad():
            gradient = torch.autograd.grad(F.softmax(self.w, -1), self.w,
                                           grad_outputs=delta.detach())[0]
        if not torch.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite FAMO task-logit gradient')
        self.w_opt.zero_grad()
        self.w.grad = gradient
        self.w_opt.step()
        if not torch.isfinite(self.w).all():
            raise FloatingPointError('Nonfinite FAMO task logits')
        self.updates += 1
        self.last_diagnostics.update(post_model_task_losses=curr_loss.detach().cpu().tolist(),
                                     task_logits_after=self.w.detach().cpu().tolist(),
                                     task_weight_updates=self.updates)
        self._previous_loss = None

    def state_dict(self):
        if self._previous_loss is not None:
            raise RuntimeError('FAMO checkpoints require a completed model and weight update')
        return dict(schema='libmoon.famo.loss_state_shared_clip.v1', config=self.config(),
                    min_losses=self.min_losses.detach().clone(), w=self.w.detach().clone(),
                    weight_optimizer=copy.deepcopy(self.w_opt.state_dict()), updates=self.updates)

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('schema') != 'libmoon.famo.loss_state_shared_clip.v1'
                or state.get('config') != self.config()):
            raise ValueError('FAMO state schema/configuration mismatch')
        for name in ('w', 'min_losses'):
            value = state.get(name)
            if (not isinstance(value, torch.Tensor) or value.shape != (self.n_tasks,)
                    or not value.is_floating_point() or not torch.isfinite(value).all()):
                raise ValueError('Invalid FAMO saved task state')
        count = state.get('updates')
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError('Invalid FAMO update counter')
        with torch.no_grad():
            self.w.copy_(state['w'].to(self.w))
        self.min_losses = state['min_losses'].detach().to(self.w).clone()
        self.w_opt.load_state_dict(copy.deepcopy(state['weight_optimizer']))
        self.updates, self._previous_loss, self.last_diagnostics = count, None, None
