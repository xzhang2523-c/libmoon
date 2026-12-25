"""Recoverable direction-conditioned PSL-HV1, using the library's PSL backbone.

The two loss variants distinguish the NeurIPS 2023 paper's piecewise formula
from the authors' public implementation. This is a common-backbone adaptation,
not a claim to reproduce their network, optimizer, random sequence, or results.
"""
import copy
import math

import numpy as np
import torch

from .workflow import ConditionalPSLWorkflow, _plain_failure


def hv1_loss(objectives, directions, reference, *, variant='author'):
    """Mean negative radial HV proxy on fixed N x M objective vectors.

    ``directions`` are strictly positive angular directions, not simplex
    preference weights. ``reference`` is in the minimization objective space.
    No objective callback or model is invoked by this function.
    """
    if variant not in ('paper', 'author'):
        raise ValueError("HV1 variant must be 'paper' or 'author'")
    if (not isinstance(objectives, torch.Tensor) or not objectives.is_floating_point()
            or objectives.ndim != 2 or not objectives.shape[0]
            or objectives.shape[1] not in (2, 3)):
        raise ValueError('HV1 needs a nonempty floating N x M tensor, M=2 or 3')
    directions = torch.as_tensor(directions, dtype=objectives.dtype, device=objectives.device)
    reference = torch.as_tensor(reference, dtype=objectives.dtype, device=objectives.device)
    if (directions.shape != objectives.shape or reference.shape != (objectives.shape[1],)
            or not torch.isfinite(objectives).all() or not torch.isfinite(directions).all()
            or not torch.isfinite(reference).all() or (directions <= 0).any()):
        raise ValueError('Finite objectives/reference and strictly positive directions required')
    m = objectives.shape[1]
    # min(dim=1) follows the author's first-index argmin at ties.
    rho = ((reference - objectives) / directions).min(dim=1).values
    if variant == 'author' and m == 3:
        proxy = rho.pow(m)
    else:
        positive = rho > 0 if variant == 'author' else rho >= 0
        proxy = torch.where(positive, rho.pow(m), rho)
    return -proxy.mean()


def sample_angular_directions(random, batch_size, n_obj):
    """Use the authors' 2/3-objective angle map and componentwise clipping.

    A caller-owned NumPy RandomState supplies angles and makes its state
    recoverable. The angular distribution matches the source but the RNG
    stream does not claim bitwise equivalence to its Torch sampler.
    """
    if not isinstance(random, np.random.RandomState):
        raise TypeError('A caller-owned numpy RandomState is required')
    if type(batch_size) is not int or batch_size < 1 or n_obj not in (2, 3):
        raise ValueError('Positive batch size and 2 or 3 objectives required')
    theta = random.uniform(0., math.pi / 2., size=(batch_size, n_obj - 1))
    if n_obj == 2:
        directions = np.column_stack((np.sin(theta[:, 0]), np.cos(theta[:, 0])))
    else:
        a, b = theta[:, 0], theta[:, 1]
        directions = np.column_stack((np.sin(a) * np.sin(b), np.sin(a) * np.cos(b), np.cos(a)))
    # This is the source's stated boundary treatment, not renormalization.
    return torch.from_numpy(np.clip(directions, .01, .99).astype(np.float32))


def _directions_tensor(directions, n_obj):
    p = torch.as_tensor(directions, dtype=torch.float32)
    if (p.ndim != 2 or not p.shape[0] or p.shape[1] != n_obj
            or not torch.isfinite(p).all() or (p <= 0).any()):
        raise ValueError('Finite N x M strictly positive angular directions required')
    return p


class HV1PSLWorkflow(ConditionalPSLWorkflow):
    """CPU/CUDA HV1 adapter; reuse the model and optimizer, with own state."""

    def __init__(self, problem, *, identity, reference, variant='author', seed=0,
                 batch_size=128, learning_rate=.001, device='cpu'):
        if type(batch_size) is not int or batch_size < 1 or problem.n_obj not in (2, 3):
            raise ValueError('HV1 requires a positive integer batch size and 2 or 3 objectives')
        ref = np.asarray(reference, dtype=np.float64)
        if ref.shape != (problem.n_obj,) or not np.isfinite(ref).all():
            raise ValueError('A finite HV1 minimization reference is required')
        if variant not in ('paper', 'author'):
            raise ValueError("HV1 variant must be 'paper' or 'author'")
        super().__init__(problem, identity=identity, seed=seed, rule='tche',
                         batch_size=batch_size, learning_rate=learning_rate, device=device)
        self.config.update(rule='hv1', reference=ref.tolist(), hv1_variant=variant,
                           direction_sampler='angular_uniform_component_clip_0.01_0.99')

    def sample_directions(self):
        return sample_angular_directions(self.random, self.config['batch_size'], self.problem.n_obj)

    def step(self):
        """One update; a problem evaluation and model forward occur when called."""
        if self.inference_only:
            raise RuntimeError('Inference-only PSL reload cannot continue training')
        if self.failed:
            raise RuntimeError('Failed conditional PSL step requires checkpoint recovery')
        self.model.train()
        phase = 'direction_sampling'
        failure_input = None
        try:
            directions = self.sample_directions().to(self.device)
            phase = 'model_and_objective'
            x = self.model(directions)
            objectives = self.problem.evaluate(x)
            failure_input = dict(objectives=objectives.detach(), directions=directions.detach(),
                                 reference=self.config['reference'],
                                 variant=self.config['hv1_variant'])
            phase = 'hv1_loss'
            loss = hv1_loss(objectives, directions, self.config['reference'],
                            variant=self.config['hv1_variant'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite HV1 objective')
            phase = 'model_update'
            self.optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1,
                                                 error_if_nonfinite=True)
            self.optimizer.step()
        except Exception as error:
            self.failed = True
            self.last_failure = dict(completed=self.completed, rule='hv1', phase=phase,
                error_type=type(error).__name__, error=str(error),
                core_input=_plain_failure(failure_input))
            raise
        self.completed += 1
        self.losses.append(float(loss.detach()))
        return dict(step=self.completed, loss=self.losses[-1], gradient_norm=float(norm),
                    objective_vector_evaluations=self.config['batch_size'],
                    method_diagnostics=dict(counts={}))

    def generate(self, directions):
        """Generate decisions from positive directions, without objective calls."""
        p = _directions_tensor(directions, self.problem.n_obj).to(self.device)
        self.model.eval()
        with torch.no_grad():
            return self.model(p).cpu().numpy()

    def state_dict(self):
        state = super().state_dict()
        state['schema'] = 'libmoon.conditional_hv1.v1'
        return state

    def load_state_dict(self, state):
        if state.get('schema') != 'libmoon.conditional_hv1.v1':
            raise ValueError('Unsupported HV1 checkpoint schema')
        compatible = copy.deepcopy(state)
        compatible['schema'] = 'libmoon.conditional_psl.v1'
        super().load_state_dict(compatible)
