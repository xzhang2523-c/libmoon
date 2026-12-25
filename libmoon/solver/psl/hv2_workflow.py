"""Recoverable HV2 for differentiable two/three-objective engineering problems.

This common-backbone adapter reuses the already supported author's HV2 loss and
angular sampler. Conditions describe gaps from the ideal, not HV1 reference
gaps or linear-scalarization utility weights.
"""
import copy

import numpy as np
import torch

from .workflow import ConditionalPSLWorkflow, _plain_failure
from .hv1_workflow import _directions_tensor, sample_angular_directions
from .multimnist_preference_workflow import hv2_loss


class HV2PSLWorkflow(ConditionalPSLWorkflow):
    """One conditional decision model; explicit ideal and caller-owned problem.

    ``problem.evaluate`` must return differentiable minimization objectives in
    the same coordinates as ``ideal``. Each observed vector must be componentwise
    at or above that ideal; violations raise, rather than shifting observations.
    """

    def __init__(self, problem, *, identity, ideal, seed=0, batch_size=128,
                 learning_rate=.001, device='cpu'):
        if type(batch_size) is not int or batch_size < 1 or problem.n_obj not in (2, 3):
            raise ValueError('HV2 requires positive integer batch size and 2 or 3 objectives')
        lower = np.asarray(ideal, dtype=np.float64)
        if lower.shape != (problem.n_obj,) or not np.isfinite(lower).all():
            raise ValueError('Finite ideal with one entry per objective required')
        super().__init__(problem, identity=identity, seed=seed, rule='tche',
                         batch_size=batch_size, learning_rate=learning_rate, device=device)
        self.config.update(rule='hv2', ideal=lower.tolist(),
            direction_sampler='angular_uniform_component_clip_0.01_0.99',
            condition_semantics='positive_angular_ideal_gap_direction',
            loss_variant='locked_author_max_power_equal_tie_subgradient')

    def sample_directions(self):
        return sample_angular_directions(self.random, self.config['batch_size'], self.problem.n_obj)

    def step(self):
        if self.inference_only:
            raise RuntimeError('Inference-only PSL reload cannot continue training')
        if self.failed:
            raise RuntimeError('Failed conditional PSL step requires checkpoint recovery')
        self.model.train();phase='direction_sampling';failure_input=None
        try:
            directions=self.sample_directions().to(self.device)
            phase='model_and_objective'
            objectives=self.problem.evaluate(self.model(directions))
            failure_input=dict(objectives=objectives.detach(),directions=directions.detach(),ideal=self.config['ideal'])
            phase='hv2_loss'
            loss=hv2_loss(objectives,directions,self.config['ideal'])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite HV2 objective')
            phase='model_update';self.optimizer.zero_grad();loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1,error_if_nonfinite=True)
            self.optimizer.step()
        except Exception as error:
            self.failed=True
            self.last_failure=dict(completed=self.completed,rule='hv2',phase=phase,
                error_type=type(error).__name__,error=str(error),core_input=_plain_failure(failure_input))
            raise
        self.completed+=1;self.losses.append(float(loss.detach()))
        return dict(step=self.completed,loss=self.losses[-1],gradient_norm=float(norm),
                    objective_vector_evaluations=self.config['batch_size'],method_diagnostics={})

    def generate(self, directions):
        inputs=_directions_tensor(directions,self.problem.n_obj).to(self.device)
        self.model.eval()
        with torch.no_grad():return self.model(inputs).cpu().numpy()

    def state_dict(self):
        state=super().state_dict();state['schema']='libmoon.conditional_hv2.v1'
        return state

    def load_state_dict(self,state):
        if state.get('schema')!='libmoon.conditional_hv2.v1':
            raise ValueError('Unsupported HV2 checkpoint schema')
        compatible=copy.deepcopy(state);compatible['schema']='libmoon.conditional_psl.v1'
        super().load_state_dict(compatible)

    def load_for_inference(self,path):
        state=torch.load(path,map_location='cpu',weights_only=True)
        source={k:v for k,v in state['config'].items() if k!='device'}
        target={k:v for k,v in self.config.items() if k!='device'}
        if state.get('schema')!='libmoon.conditional_hv2.v1' or source!=target:
            raise ValueError('HV2 inference checkpoint contract differs')
        if not all(torch.isfinite(t).all() for t in state['model'].values()):
            raise ValueError('Nonfinite HV2 predictor')
        self.model.load_state_dict(state['model'],strict=True)
        self.completed=state['completed'];self.inference_only=True
        return self
