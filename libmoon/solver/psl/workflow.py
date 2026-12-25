"""Recoverable CPU/CUDA workflow for one conditional Pareto-set model.

Uses the inherited SimplePSLModel, Dirichlet sampling, aggregation, SVH-PSL or the
decision-space EPO/PMGDA cores, Adam and gradient clipping. This is an
explicitly seeded source bridge, not an unidentified historical paper run.
"""
import copy
import hashlib
from importlib.metadata import version
import math
from pathlib import Path
import platform

import numpy as np
import torch

from libmoon.model.simple import SimplePSLModel
from libmoon.util.constant import get_agg_func
from libmoon.util.gradient import get_moo_Jacobian_batch


def _runtime_signature(rule):
    signature = dict(torch=str(torch.__version__), numpy=np.__version__)
    if rule not in ('epo', 'pmgda'):
        return signature
    root = Path(__file__).resolve().parents[2]
    names = ['solver/psl/workflow.py', 'model/simple.py', 'util/gradient.py',
             'util/constant.py', 'solver/gradient/methods/core/lp_validation.py']
    if rule == 'epo':
        names.append('solver/gradient/methods/epo_solver.py')
    else:
        names.extend(['solver/gradient/methods/pmgda_solver.py',
                      'solver/gradient/methods/core/mgda_core.py', 'config/pmgda.json'])
    signature.update(python=platform.python_version(), system=platform.system(),
        cvxopt=version('cvxopt'), cvxpy=version('cvxpy'),
        implementation={name:hashlib.sha256((root/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                        for name in names})
    return signature


def _plain_failure(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {str(key):_plain_failure(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_failure(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class ConditionalPSLWorkflow:
    def __init__(self, problem, *, identity, seed=0, rule='tche', batch_size=128,
                 learning_rate=.001, device='cpu', svh_alpha=0.1, svh_local=True, svh_ideal=None):
        if rule not in ('ls', 'tche', 'epo', 'pmgda', 'svh_psl') or batch_size < 1:
            raise ValueError('Choose ls, tche, epo, pmgda or svh_psl and a positive batch size')
        self.problem = problem
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Conditional PSL supports cpu or cuda devices')
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('Conditional PSL requested CUDA but CUDA is unavailable')
            self.device = torch.device('cuda', torch.cuda.current_device() if self.device.index is None else self.device.index)
            if rule in ('epo', 'pmgda'):
                raise ValueError('EPO/PMGDA conditional PSL recovery currently supports CPU only')
        self.config = dict(identity=identity, seed=seed, rule=rule,
                           batch_size=batch_size, learning_rate=learning_rate,
                           n_var=problem.n_var, n_obj=problem.n_obj,
                           bounds=[np.asarray(problem.lbound).tolist(),
                                   np.asarray(problem.ubound).tolist()])
        if rule == 'svh_psl':
            if batch_size < 2 or not math.isfinite(svh_alpha) or svh_alpha < 0:
                raise ValueError('SVH requires at least two preferences and finite alpha >= 0')
            ideal = np.zeros(problem.n_obj) if svh_ideal is None else np.asarray(svh_ideal, dtype=float)
            if ideal.shape != (problem.n_obj,) or not np.isfinite(ideal).all():
                raise ValueError('Invalid SVH ideal point')
            self.config.update(svh_alpha=float(svh_alpha), svh_local=bool(svh_local),
                               svh_ideal=ideal.tolist())
        if self.device.type == 'cuda':
            self.config['device'] = str(self.device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.model = SimplePSLModel(problem).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.random = np.random.RandomState(seed)
        self.completed = 0
        self.losses = []
        self.method_diagnostics = dict(lp_calls=0, lp_fallbacks=0, lp_nonoptimal=0,
                                       lp_failures=0, lp_validation_rejections=0, prediction_steps=0,
                                       qp_calls=0, qp_restarts=0, qp_nonoptimal=0)
        self.failed = False
        self.last_failure = None
        self.inference_only = False

    def _runtime(self):
        signature = _runtime_signature(self.config['rule'])
        if self.device.type == 'cuda':
            signature.update(device=str(self.device), cuda=torch.version.cuda,
                hardware=torch.cuda.get_device_name(self.device),
                capability=list(torch.cuda.get_device_capability(self.device)),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                tf32=torch.backends.cuda.matmul.allow_tf32)
        return signature

    def step(self):
        if self.inference_only:
            raise RuntimeError('Inference-only PSL reload cannot continue training')
        if self.failed:
            raise RuntimeError('Failed conditional PSL step requires checkpoint recovery')
        self.model.train()
        rule = self.config['rule']
        phase = 'preference_sampling'
        failure_input = None
        try:
            p = torch.tensor(self.random.dirichlet(np.ones(self.problem.n_obj),
                                                  self.config['batch_size']), dtype=torch.float32, device=self.device)
            phase = 'model_and_objective'
            x = self.model(p)
            objectives = self.problem.evaluate(x)
            if rule in ('epo', 'pmgda'):
                # Match BasePSLSolver: differentiate in decision space, use
                # per-preference core coefficients, and retain its mean over
                # both the preference and objective dimensions.
                phase = 'decision_jacobian'
                x_var = x.detach().requires_grad_(True)
                f_var = self.problem.evaluate(x_var)
                jacobians = get_moo_Jacobian_batch(x_var, f_var, self.problem.n_obj)
                if rule == 'epo':
                    from libmoon.solver.gradient.methods.epo_solver import EPOCore
                    core = EPOCore(n_var=self.problem.n_var, prefs=p, lp_time_limit_ms=None)
                else:
                    from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore
                    core = PMGDACore(n_var=self.problem.n_var, prefs=p)
                phase = 'preference_core'
                coefficients = []
                for i in range(len(p)):
                    failure_input = dict(index=i, preference=p[i].detach().cpu().tolist(),
                        losses=objectives[i].detach().cpu().tolist(),
                        jacobian=jacobians[i].detach().cpu().tolist())
                    try:
                        coefficients.append(core.get_alpha(jacobians[i], objectives[i].detach(), i))
                    except Exception:
                        if rule == 'epo':
                            lp = core.epo_lp_arr[i]
                            failure_input['solver'] = dict(status=lp.last_status,
                                lp_data=lp.last_lp_data, certificate=lp.last_certificate)
                        else:
                            failure_input['solver_diagnostics'] = core.diagnostics
                        raise
                alpha = torch.stack(coefficients).to(objectives)
                if not torch.isfinite(alpha).all():
                    raise FloatingPointError('Nonfinite conditional PSL coefficients')
                loss = (alpha * objectives).mean()
                if rule == 'epo':
                    counts = dict(lp_calls=len(p),
                                  lp_fallbacks=sum(lp.fallback_count for lp in core.epo_lp_arr))
                else:
                    counts = {k:int(core.diagnostics.get(k, 0)) for k in self.method_diagnostics}
            elif rule == 'svh_psl':
                from .svh import svh_loss
                phase = 'stein_update'
                loss = svh_loss(objectives, p, self.config['svh_ideal'],
                                alpha=self.config['svh_alpha'], local=self.config['svh_local'])
                counts = {}
            else:
                loss = get_agg_func(rule)(objectives, p).mean()
                counts = {}
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite conditional PSL objective')
            phase = 'model_update'
            self.optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1,
                                                 error_if_nonfinite=True)
            self.optimizer.step()
        except Exception as error:
            self.failed = True
            self.last_failure = dict(completed=self.completed, rule=rule, phase=phase,
                error_type=type(error).__name__, error=str(error), core_input=_plain_failure(failure_input))
            raise
        self.completed += 1
        self.losses.append(float(loss.detach()))
        for key, value in counts.items():
            self.method_diagnostics[key] += int(value)
        return dict(step=self.completed, loss=self.losses[-1], gradient_norm=float(norm),
            objective_vector_evaluations=self.config['batch_size'] * (2 if rule in ('epo', 'pmgda') else 1),
            method_diagnostics=dict(counts))

    def generate(self, preferences):
        """Generate decisions only, without evaluating the problem."""
        p = torch.as_tensor(preferences, dtype=torch.float32, device=self.device)
        if p.ndim != 2 or p.shape[1] != self.problem.n_obj or not torch.isfinite(p).all():
            raise ValueError('Finite preference matrix required')
        if (p < 0).any() or not torch.allclose(p.sum(1), torch.ones(len(p), device=p.device), atol=1e-6):
            raise ValueError('Preferences must lie on the simplex')
        self.model.eval()
        with torch.no_grad():
            return self.model(p).cpu().numpy()

    def predict(self, preferences):
        """Generate and evaluate decisions; one objective vector per row."""
        x = self.generate(preferences)
        with torch.no_grad():
            y = self.problem.evaluate(torch.from_numpy(x).to(self.device)).cpu().numpy()
        return x, y

    def state_dict(self):
        if self.inference_only:
            raise RuntimeError('Inference-only PSL reload cannot create a training checkpoint')
        if self.failed:
            raise RuntimeError('Failed conditional PSL step requires checkpoint recovery')
        n = self.random.get_state()
        state = dict(schema='libmoon.conditional_psl.v1', config=self.config,
            completed=self.completed, losses=self.losses, model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(),
            sampling_rng=[n[0], n[1].tolist(), n[2], n[3], n[4]],
            runtime=self._runtime())
        if self.config['rule'] in ('epo', 'pmgda'):
            state['schema'] = 'libmoon.conditional_psl.preference_core.v1'
            state['method_diagnostics'] = self.method_diagnostics
        return copy.deepcopy(state)

    def load_state_dict(self, state):
        schema = ('libmoon.conditional_psl.preference_core.v1'
                  if self.config['rule'] in ('epo', 'pmgda') else 'libmoon.conditional_psl.v1')
        if state['schema'] != schema or state['config'] != self.config:
            raise ValueError('Conditional PSL checkpoint contract differs')
        if state['runtime'] != self._runtime():
            raise ValueError('Conditional PSL numerical runtime differs')
        if len(state['losses']) != state['completed']:
            raise ValueError('Invalid completed-step history')
        if schema != 'libmoon.conditional_psl.v1':
            diagnostics = state.get('method_diagnostics')
            if (not isinstance(diagnostics, dict) or diagnostics.keys() != self.method_diagnostics.keys()
                    or any(type(v) is not int or v < 0 for v in diagnostics.values())):
                raise ValueError('Invalid conditional PSL method diagnostics')
            self.method_diagnostics = copy.deepcopy(diagnostics)
        self.model.load_state_dict(state['model'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.completed, self.losses = state['completed'], list(state['losses'])
        n = state['sampling_rng']
        self.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
        self.failed = False
        self.last_failure = None
        self.inference_only = False

    def save(self, path):
        path = Path(path)
        temporary = path.with_suffix(path.suffix+'.tmp')
        torch.save(self.state_dict(), temporary)
        temporary.replace(path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))

    def load_for_inference(self, path):
        """Load only predictor weights on CPU/CUDA, with no training continuation.

        The problem, bounds, method, reference and sampling contract must still
        match. Numerical-device identity is relaxed only for this read-only
        predictor; optimizer and training RNG are deliberately not restored.
        """
        state = torch.load(path, map_location='cpu', weights_only=True)
        expected_schema = ('libmoon.conditional_hv1.v1' if self.config['rule'] == 'hv1' else
            'libmoon.conditional_psl.preference_core.v1' if self.config['rule'] in ('epo', 'pmgda')
            else 'libmoon.conditional_psl.v1')
        source = {k:v for k,v in state['config'].items() if k != 'device'}
        target = {k:v for k,v in self.config.items() if k != 'device'}
        if state.get('schema') != expected_schema or source != target:
            raise ValueError('Conditional PSL inference checkpoint contract differs')
        if not all(torch.isfinite(tensor).all() for tensor in state['model'].values()):
            raise ValueError('Nonfinite conditional PSL predictor')
        self.model.load_state_dict(state['model'], strict=True)
        self.completed = state['completed']
        self.inference_only = True
        return self
