"""SDMGrad supervised three-sample rule with independent gradient buffers.

Adapted from OptMN-Lab/SDMGrad 8333f9ec8b2194949d9d6079606dde617a5e2d6d,
methods/weight_methods.py and supervised run.sh (MIT, copyright 2023 ml-opt-lab).
See third_party/SDMGrad-LICENSE.txt. The author's list-multiplication cache alias
is repaired explicitly. Inner-loop samples are reused as in its supervised code;
this is not a claim of the paper's per-inner-iteration resampling theorem recipe.
"""
import time

import numpy as np
import torch


class SDMGradCore:
    def __init__(self, n_tasks, *, lamda=.3, niter=20, max_norm=1.,
                 gram_normalization='pooled_self_norms', core_precision='float64'):
        if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks < 2:
            raise ValueError('SDMGrad needs at least two tasks')
        if isinstance(niter, bool) or not isinstance(niter, int) or niter < 1:
            raise ValueError('SDMGrad niter must be a positive integer')
        if not np.isfinite(lamda) or lamda < 0 or not np.isfinite(max_norm) or max_norm < 0:
            raise ValueError('Invalid SDMGrad configuration')
        if gram_normalization not in ('pooled_self_norms', 'author_cross_diagonal'):
            raise ValueError('Unknown SDMGrad Gram normalization')
        if core_precision not in ('float64', 'author_float32'):
            raise ValueError('Unknown SDMGrad core precision')
        self.n_tasks, self.lamda, self.niter, self.max_norm = n_tasks, float(lamda), niter, float(max_norm)
        self.gram_normalization = gram_normalization
        self.core_precision = core_precision
        self.weight_dtype = torch.float64 if core_precision == 'float64' else torch.float32
        self.w = torch.full((n_tasks,), 1 / n_tasks, dtype=self.weight_dtype)
        self.updates = 0
        self.last_diagnostics = None

    def config(self):
        result = dict(identity='sdmgrad_three_sample_pooled_norm_shared_clip.v1'
                    if self.gram_normalization == 'pooled_self_norms'
                    else 'sdmgrad_three_sample_author_scale_shared_clip.v1', n_tasks=self.n_tasks,
                    lamda=self.lamda, niter=self.niter, max_norm=self.max_norm,
                    inner_optimizer='SGD', inner_lr=10., inner_momentum=.5,
                    momentum_reset='each_model_update', weights_warm_start=True,
                    projection='Euclidean_simplex_numpy_float64', dtype='float32',
                    Gram_scale=self.gram_normalization,
                    scale_epsilon=1e-4,
                    independent_gradient_buffers=True, samples_per_update=3,
                    inner_samples='reuse_two_auxiliary_batches_for_all_inner_steps',
                    shared_task_multiplier=self.n_tasks,
                    private_gradient='sum_raw_task_gradients_from_all_three_samples')
        if self.core_precision == 'float64':
            result['identity'] = result['identity'].replace('_shared_clip.v1', '_fp64_core_shared_clip.v2')
            result['core_precision'] = 'float64'
            result['weight_state_dtype'] = 'float64'
            result['output_dtype'] = 'float32'
        return result

    @staticmethod
    def simplex(value):
        v = np.asarray(value, dtype=np.float64)
        if v.sum() == 1 and np.all(v >= 0):
            return v
        u = np.sort(v)[::-1]
        cumulative = np.cumsum(u)
        indices = np.nonzero(u * np.arange(1, len(v) + 1) > cumulative - 1)[0]
        threshold = float(cumulative[indices[-1]] - 1) / (indices[-1] + 1)
        return (v - threshold).clip(min=0)

    def get_gradient(self, jacobians):
        if not isinstance(jacobians, (list, tuple)) or len(jacobians) != 3:
            raise ValueError('SDMGrad requires zeta, xi1 and xi2 gradient matrices')
        first = jacobians[0]
        if (not isinstance(first, torch.Tensor) or first.ndim != 2
                or first.shape[0] != self.n_tasks or first.shape[1] < 1):
            raise ValueError('Expected shared task gradient matrices (m, p)')
        for row in jacobians:
            if (not isinstance(row, torch.Tensor) or row.shape != first.shape
                    or row.dtype != torch.float32 or row.device != first.device
                    or not torch.isfinite(row).all()):
                raise ValueError('Expected three matching finite float32 gradient matrices')
        start = time.perf_counter()
        # Keep model/task gradients in FP32. Form the small Gram and iterate
        # coefficients in FP64: FP32 reduction noise can amplify across the
        # author's 20 projected momentum steps. No equation or budget changes.
        zeta, xi1, xi2 = [row.detach().to(dtype=self.weight_dtype).T.contiguous() for row in jacobians]
        gram = xi1.T @ xi2
        if self.gram_normalization == 'author_cross_diagonal':
            radicand = torch.diag(gram) + 1e-4
        else:
            # Independent cross inner products can be negative. Their sign is
            # retained in gram. Scale only by positive pooled self norms; this
            # equals the author's scale for identical auxiliary matrices.
            radicand = .5 * (torch.diag(xi1.T @ xi1) + torch.diag(xi2.T @ xi2)) + 1e-4
        if (radicand < 0).any():
            raise FloatingPointError('SDMGrad author cross-diagonal scale is undefined for these samples')
        scale = torch.sqrt(radicand).mean()
        if not torch.isfinite(scale) or scale <= 0:
            raise FloatingPointError('Invalid SDMGrad author Gram scale')
        gram = gram / scale.pow(2)
        average = gram.mean(1)
        self.w = self.w.detach().to(first.device).requires_grad_(True)
        optimizer = torch.optim.SGD([self.w], lr=10, momentum=.5)
        for _ in range(self.niter):
            optimizer.zero_grad()
            self.w.grad = torch.mv(gram, self.w.detach()) + self.lamda * average
            optimizer.step()
            projected = self.simplex(self.w.detach().cpu().numpy())
            with torch.no_grad():
                self.w.copy_(torch.from_numpy(projected).to(self.w))
        self.w.requires_grad_(False)
        direction = ((zeta * self.w).sum(1) + self.lamda * zeta.mean(1)) / (1 + self.lamda)
        direction = (direction * self.n_tasks).to(first.dtype)
        if not torch.isfinite(direction).all():
            raise FloatingPointError('Nonfinite SDMGrad direction')
        self.updates += 1
        self.last_diagnostics = dict(sdmgrad_weights=self.w.detach().cpu().tolist(),
            sdmgrad_lambda=self.lamda, inner_steps=self.niter, method_updates=self.updates,
            Gram_scale=float(scale), cross_Gram_asymmetry=float((gram - gram.T).abs().max()),
            independent_gradient_buffers=True, solver_seconds=time.perf_counter() - start)
        return direction

    def backward(self, losses, shared_parameters):
        shared = list(shared_parameters)
        if losses.shape != (3, self.n_tasks) or not shared or not torch.isfinite(losses).all():
            raise ValueError('SDMGrad requires three complete task-loss vectors')
        sizes = [p.numel() for p in shared]
        matrices = []
        # Independent storage is essential: [tensor] * 3 in the author adapter
        # overwrites zeta and xi1 when collecting xi2.
        for sample in range(3):
            columns = losses.new_empty((sum(sizes), self.n_tasks))
            for task in range(self.n_tasks):
                losses[sample, task].backward(retain_graph=(sample, task) != (2, self.n_tasks - 1))
                columns[:, task] = torch.cat([p.grad.detach().reshape(-1) if p.grad is not None
                                             else torch.zeros_like(p).reshape(-1) for p in shared])
                for parameter in shared:
                    parameter.grad = None
            matrices.append(columns.T)
        direction = self.get_gradient(matrices)
        offset = 0
        for parameter, size in zip(shared, sizes):
            parameter.grad = direction[offset:offset + size].reshape_as(parameter).clone()
            offset += size
        if self.max_norm > 0:
            norm = torch.nn.utils.clip_grad_norm_(shared, self.max_norm)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite SDMGrad shared gradient')
            self.last_diagnostics['shared_preclip_grad_norm'] = float(norm)
        return direction

    def state_dict(self):
        schema = 'libmoon.sdmgrad.v2' if self.core_precision == 'float64' else 'libmoon.sdmgrad.v1'
        return dict(schema=schema, config=self.config(), updates=self.updates,
                    weights=self.w.detach().cpu().clone())

    def load_state_dict(self, state):
        schema = 'libmoon.sdmgrad.v2' if self.core_precision == 'float64' else 'libmoon.sdmgrad.v1'
        if (not isinstance(state, dict) or state.get('schema') != schema
                or state.get('config') != self.config()):
            raise ValueError('SDMGrad checkpoint configuration mismatch')
        count, weights = state.get('updates'), state.get('weights')
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError('Invalid SDMGrad update counter')
        if (not isinstance(weights, torch.Tensor) or weights.shape != (self.n_tasks,)
                or weights.dtype != self.weight_dtype or not torch.isfinite(weights).all()
                or (weights < 0).any() or abs(float(weights.sum()) - 1) > 1e-6):
            raise ValueError('Invalid SDMGrad saved simplex weights')
        self.w, self.updates = weights.detach().cpu().clone(), count
        self.last_diagnostics = None
