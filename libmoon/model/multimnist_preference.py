"""Explicit LS weights and full-parameter EPO/PMGDA for two-task MultiMNIST.

This independent adapter leaves the frozen four-method trainer unchanged.
Target rays describe objective ratios, not linear-scalarization weights.
PMGDA coefficients are transported without clipping or simplex normalization.
"""
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader

from libmoon.model.lenet import MultiLeNet
from libmoon.model.preference_update import pmgda_parameter_step
from libmoon.problem.mtl.objectives import from_name
from libmoon.solver.gradient.methods.epo_solver import EPOCore
from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore, constraint
from libmoon.util.gradient import calc_gradients_mtl, evaluate_mtl_objectives, flatten_grads

SCHEMA = 'libmoon.multimnist.preference.epoch.v1'
METHODS = {'ls':'ls_fixed_weights_full_loss', 'epo':'epo_full_parameter', 'pmgda':'pmgda_full_parameter'}
TIMING_FIELDS = {'transfer_seconds', 'forward_seconds', 'jacobian_seconds', 'core_seconds',
                 'backward_transport_seconds', 'optimizer_seconds', 'update_seconds'}


def _json_value(value):
    return json.loads(json.dumps(value,allow_nan=False))


def _cpu_state(value):
    if isinstance(value,torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value,dict):
        return {key:_cpu_state(item) for key,item in value.items()}
    if isinstance(value,list):
        return [_cpu_state(item) for item in value]
    if isinstance(value,tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


def _plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key:_plain(item) for key,item in value.items()}
    if isinstance(value, (tuple,list)):
        return [_plain(item) for item in value]
    return value


def _runtime():
    from libmoon.model import lenet, preference_update
    from libmoon.solver.gradient.methods import epo_solver, pmgda_solver
    from libmoon.solver.gradient.methods.core import lp_validation
    from libmoon.util import gradient
    paths = [Path(__file__),Path(lenet.__file__),Path(preference_update.__file__),
             Path(epo_solver.__file__),Path(pmgda_solver.__file__),Path(lp_validation.__file__),
             Path(gradient.__file__)]
    return dict(versions={key:importlib.metadata.version(key) for key in ['torch','numpy','cvxpy','cvxopt']},
        implementation={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_enabled=torch.backends.cudnn.enabled,cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,
        matmul_precision=torch.get_float32_matmul_precision(),threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),cuda_runtime=torch.version.cuda)


def _preference(method, weights, ray):
    if method not in METHODS:
        raise ValueError('method must be ls, epo or pmgda')
    if method == 'ls':
        if ray is not None or weights is None:
            raise ValueError('LS requires weights and does not take a target ray')
        values = np.asarray(weights,dtype=np.float64)
    else:
        if weights is not None or ray is None:
            raise ValueError('EPO/PMGDA require a target ray, not scalarization weights')
        values = np.asarray(ray,dtype=np.float64)
    if (values.shape != (2,) or not np.isfinite(values).all() or (values<0).any()
            or abs(float(values.sum())-1.)>1e-8):
        raise ValueError('Use finite nonnegative two-task weights/ray summing to one')
    if method == 'epo' and (values<=0).any():
        raise ValueError('EPO requires a strictly positive target ray')
    return values


def apply_full_parameter_direction(model, jacobian, coefficients):
    """Combine actual task gradients in CPU float64, then cast the final direction.

    Every shared and private parameter appears in the same fixed layout. The
    right task has zero columns for the left head and conversely, so its own
    coefficient weights each private gradient. Signed PMGDA values are retained.
    """
    parameters = list(model.named_parameters())
    count = sum(parameter.numel() for _,parameter in parameters)
    jac = jacobian.detach().to(device='cpu',dtype=torch.float64)
    alpha = torch.as_tensor(coefficients,dtype=torch.float64,device='cpu').detach()
    if jac.shape != (2,count) or alpha.shape != (2,) or not torch.isfinite(jac).all() or not torch.isfinite(alpha).all():
        raise ValueError('Full two-task Jacobian and finite matching coefficients required')
    direction = alpha@jac
    if not torch.isfinite(direction).all():
        raise FloatingPointError('Nonfinite full-parameter direction')
    offset = 0
    largest_error = 0.
    for _,parameter in parameters:
        size = parameter.numel()
        exact = direction[offset:offset+size]
        parameter.grad = exact.reshape_as(parameter).to(device=parameter.device,dtype=parameter.dtype).clone()
        largest_error = max(largest_error,float((parameter.grad.detach().cpu().double().reshape(-1)-exact).abs().max()))
        offset += size
    normalized = largest_error/max(1.,float(direction.abs().max()))
    # Same caller-dtype reconstruction scale used by the existing PMGDA core.
    limit = max(1e-7,16*torch.finfo(next(model.parameters()).dtype).eps)
    if not np.isfinite(normalized) or normalized>limit:
        raise FloatingPointError('Caller dtype cannot represent the full-parameter direction')
    return dict(transport_normalized_max_error=normalized,transport_limit=limit)


class MultiMNISTPreferenceTrainer:
    """Author LeNet with explicit, independently named preference rules.

    LS differentiates its specified weighted loss through all parameters. EPO
    and PMGDA solve on complete shared+private task gradients in CPU float64;
    the final combined gradient is cast to model float32. There is no gradient
    clipping, objective shift, loss normalization, or coefficient renormalization.
    Legacy Adam retains its historical trajectory. Opt-in PMGDA backtracking
    applies the raw direction with same-batch finite-step acceptance; neither
    policy establishes convergence on an independent stochastic evaluation set.
    """
    def __init__(self, method, seed, device='cpu', batch_size=256, learning_rate=.001, *,
                 weights=None, ray=None, pmgda_sigma=.95, pmgda_h_tol=.01,
                 step_policy='legacy_adam'):
        values = _preference(method,weights,ray)
        if method != 'pmgda' and (pmgda_sigma != .95 or pmgda_h_tol != .01):
            raise ValueError('PMGDA settings apply only to pmgda')
        if step_policy not in ('legacy_adam', 'directional_backtracking'):
            raise ValueError('Choose legacy_adam or directional_backtracking')
        if method != 'pmgda' and step_policy != 'legacy_adam':
            raise ValueError('Directional backtracking applies only to PMGDA')
        self.step_policy = step_policy
        if type(seed) is not int or not 0<=seed<2**32:
            raise ValueError('seed must be a uint32 integer')
        if type(batch_size) is not int or batch_size<1:
            raise ValueError('batch_size must be a positive integer')
        if not np.isfinite(learning_rate) or learning_rate<=0:
            raise ValueError('learning_rate must be finite and positive')
        self.seed,self.batch_size,self.learning_rate=seed,batch_size,float(learning_rate)
        self.device=torch.device(device)
        if self.device.type not in ['cpu','cuda']:
            raise ValueError('CPU or CUDA required')
        random.seed(seed);np.random.seed(seed);torch.random.default_generator.manual_seed(seed)
        if self.device.type=='cuda':
            torch.cuda.manual_seed_all(seed)
        self.generator=torch.Generator(device='cpu').manual_seed(seed)
        self.model=MultiLeNet((1,36,36),architecture='pmtl_2019').float().to(self.device)
        self.optimizer=(torch.optim.Adam(self.model.parameters(),lr=self.learning_rate)
                        if step_policy=='legacy_adam' else
                        torch.optim.SGD(self.model.parameters(),lr=self.learning_rate))
        self.objectives=from_name(['CrossEntropyLoss','CrossEntropyLoss'],['l','r'])
        self.completed_epochs=self.global_updates=0
        self._at_epoch_boundary=True
        self.preference_method = method
        self.method = METHODS[method]
        if step_policy == 'directional_backtracking':
            self.method += '.same_batch_directional.v2'
        self.preference = values.tolist()
        self.preference_kind = 'scalarization_weights' if method=='ls' else 'target_objective_ray'
        dimension = sum(parameter.numel() for parameter in self.model.parameters())
        prefs = torch.tensor(values[None,:],dtype=torch.float64)
        self.core = (EPOCore(dimension,prefs,lp_scaling=True,lp_time_limit_ms=None) if method=='epo' else
                     PMGDACore(dimension,prefs,sigma=pmgda_sigma,h_tol=pmgda_h_tol,lp_scaling=True)
                     if method=='pmgda' else None)
        self.runtime = _runtime()
        self.history = []

    def _config(self):
        config = dict(method=self.method,seed=self.seed,batch_size=self.batch_size,
            learning_rate=self.learning_rate,architecture='pmtl_2019',dtype='float32',
            input_dim=[1,36,36],device_type=self.device.type,optimizer='Adam',betas=[.9,.999],
            eps=1e-8,weight_decay=0.,shuffle='one_cpu_randperm_per_epoch',drop_last=False)
        config.update(preference_method=self.preference_method,task_order=['l','r'],
            preference_kind=self.preference_kind,preference=self.preference,
            gradient_semantics=METHODS[self.preference_method]+'.v1',gradient_space='all_shared_and_private_parameters',
            private_head_rule='same_task_coefficient_as_shared',gradient_clipping=None,
            objective_shift=None,loss_normalization=None,
            core_dtype=None if self.preference_method=='ls' else 'cpu_float64',
            transport=('float32_weighted_loss_backward' if self.preference_method=='ls'
                       else 'fp64_combination_then_fp32_final_gradient'))
        if self.preference_method=='epo':
            config.update(epo_importance=(1/np.asarray(self.preference)).tolist(),epo_eps=1e-4,
                          lp_scaling=True,lp_time_limit_ms=None)
        if self.preference_method=='pmgda':
            config.update(pmgda_h_tol=self.core.h_eps,pmgda_sigma=self.core.sigma,
                          pmgda_constraint='raw_loss_pbi_perpendicular_distance',lp_scaling=True)
        if self.step_policy=='directional_backtracking':
            config.update(optimizer='SGD',momentum=0.,step_policy='pmgda_same_batch_directional_backtracking.v1',
                          acceptance_scope='current unchanged minibatch only',max_backtracks=40,armijo=1e-4)
            config.pop('betas');config.pop('eps')
        return config

    def _sync(self):
        if self.device.type=='cuda':
            torch.cuda.synchronize(self.device)

    def _method_state(self):
        state = dict(method=self.preference_method)
        if self.preference_method=='epo':
            lp = self.core.epo_lp_arr[0]
            names = ['gamma','mu_rl','last_move','last_status','last_certificate',
                     'last_construction_precision','last_lp_data','fallback_count','failure_count']
            state['values'] = {name:_plain(getattr(lp,name)) for name in names}
            state['parameters'] = {name:_plain(getattr(lp,name).value)
                                   for name in ['alpha','C','Ca','masked_C','dom_rhs','rhs']}
        elif self.preference_method=='pmgda':
            state['diagnostics'] = _plain(self.core.diagnostics)
        return _json_value(state)

    def _load_method_state(self,state):
        if state.get('method')!=self.preference_method:
            raise ValueError('Preference method state mismatch')
        if self.preference_method=='epo':
            lp = self.core.epo_lp_arr[0]
            for name,value in state['values'].items():
                if name=='last_lp_data' and value is not None:
                    value = {key:np.asarray(item,dtype=np.float64) for key,item in value.items()}
                setattr(lp,name,copy.deepcopy(value))
            for name,value in state['parameters'].items():
                getattr(lp,name).value = None if value is None else np.asarray(value,dtype=np.float64)
        elif self.preference_method=='pmgda':
            self.core.diagnostics = copy.deepcopy(state['diagnostics'])

    def train_epoch(self,dataset,*,on_update=None):
        if not self._at_epoch_boundary:
            raise RuntimeError('Restore a completed checkpoint after an interrupted epoch')
        if not len(dataset):
            raise ValueError('Cannot train an empty dataset')
        if on_update is not None and not callable(on_update):
            raise TypeError('on_update must be callable')
        self._at_epoch_boundary = False
        order = torch.randperm(len(dataset),generator=self.generator)
        digest = hashlib.sha256(order.numpy().astype('<i8',copy=False).tobytes()).hexdigest()
        loader = DataLoader(dataset,batch_size=self.batch_size,sampler=order.tolist(),num_workers=0,
                            drop_last=False,generator=torch.Generator().manual_seed(0))
        self.model.train()
        totals = np.zeros(2,dtype=np.float64)
        samples = updates = 0
        for index,batch in enumerate(loader):
            self._sync();started = tick = time.perf_counter()
            batch = {key:value.to(self.device) if isinstance(value,torch.Tensor) else value for key,value in batch.items()}
            batch['data'] = batch['data'].float()
            if batch['data'].shape[1:]!=(1,36,36) or not torch.isfinite(batch['data']).all():
                raise ValueError('Expected finite raw MultiMNIST images (N,1,36,36)')
            self._sync();transfer = time.perf_counter()-tick;tick=time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)
            losses = torch.stack(evaluate_mtl_objectives(self.model(batch['data']),batch,self.objectives))
            if not torch.isfinite(losses).all():
                raise FloatingPointError('Nonfinite preference task loss')
            self._sync();forward = time.perf_counter()-tick
            jacobian_seconds = core_seconds = 0.
            diagnostics = {}
            if self.preference_method=='ls':
                alpha = torch.tensor(self.preference,dtype=torch.float64)
                tick = time.perf_counter()
                (losses*losses.new_tensor(self.preference)).sum().backward()
                self._sync();transport = time.perf_counter()-tick
            else:
                tick = time.perf_counter()
                gradients = calc_gradients_mtl(batch['data'],batch,self.model,self.objectives,
                                               losses=losses,include_private=True)
                jacobian = torch.stack([flatten_grads(value) for value in gradients]).cpu().double()
                self._sync();jacobian_seconds=time.perf_counter()-tick;tick=time.perf_counter()
                core_losses = losses.detach().cpu().double()
                alpha = self.core.get_alpha(jacobian,core_losses,0).detach().cpu().double()
                core_seconds = time.perf_counter()-tick
                if self.preference_method=='epo':
                    lp = self.core.epo_lp_arr[0]
                    diagnostics.update(branch=lp.last_move,epo_imbalance=lp.mu_rl,
                        solver_status=lp.last_status,lp_certificate=_plain(lp.last_certificate),
                        construction_precision=lp.last_construction_precision)
                else:
                    h = float(constraint(core_losses,pref=torch.tensor(self.preference,dtype=torch.float64)))
                    diagnostics.update(branch='prediction' if h<=self.core.h_eps else 'correction',
                        constraint_value=h,core_diagnostics=_plain(self.core.diagnostics))
                tick = time.perf_counter()
                diagnostics.update(apply_full_parameter_direction(self.model,jacobian,alpha))
                self._sync();transport=time.perf_counter()-tick
            if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in self.model.parameters()):
                raise FloatingPointError('Missing/nonfinite preference gradient')
            tick = time.perf_counter()
            if self.step_policy=='directional_backtracking':
                def evaluate_trial():
                    return torch.stack(evaluate_mtl_objectives(self.model(batch['data']),batch,self.objectives))
                diagnostics.update(pmgda_parameter_step(self.model,jacobian,core_losses,self.preference,
                    evaluate_trial,learning_rate=self.learning_rate,h_tol=self.core.h_eps))
            else:
                self.optimizer.step()
            self._sync();optimizer=time.perf_counter()-tick
            if any(not torch.isfinite(parameter).all() for parameter in self.model.parameters()):
                raise FloatingPointError('Nonfinite preference model')
            self.global_updates+=1;updates+=1
            count=len(batch['data']);samples+=count
            values=losses.detach().cpu().tolist();totals+=np.asarray(values)*count
            event=dict(global_update=self.global_updates,epoch=self.completed_epochs+1,batch_index=index,
                sample_count=count,task_losses=values,coefficients=alpha.tolist(),
                coefficient_semantics=('signed_not_normalized_pmgda' if self.preference_method=='pmgda'
                    else 'simplex_epo' if self.preference_method=='epo' else 'fixed_simplex_ls'),method_identity=self.method,
                preference_kind=self.preference_kind,preference=self.preference,device=str(self.device),
                transfer_seconds=transfer,forward_seconds=forward,jacobian_seconds=jacobian_seconds,
                core_seconds=core_seconds,backward_transport_seconds=transport,optimizer_seconds=optimizer,
                update_seconds=time.perf_counter()-started,**diagnostics)
            self.history.append(copy.deepcopy(event))
            if on_update is not None:
                on_update(copy.deepcopy(event))
        if samples!=len(dataset):
            raise RuntimeError('Epoch did not visit every supplied row')
        self.completed_epochs+=1;self._at_epoch_boundary=True
        return dict(completed_epochs=self.completed_epochs,global_updates=self.global_updates,
                    updates=updates,sample_count=samples,task_losses=(totals/samples).tolist(),batch_order_sha256=digest)

    def state_dict(self,*,context=None):
        if not self._at_epoch_boundary:
            raise RuntimeError('Training checkpoints require a completed epoch boundary')
        context = _json_value({} if context is None else context)
        if not isinstance(context,dict):
            raise TypeError('Checkpoint context must be a JSON object')
        rng = np.random.get_state()
        return _cpu_state(dict(schema=SCHEMA,config=self._config(),runtime=self.runtime,context=context,
            completed_epochs=self.completed_epochs,global_updates=self.global_updates,
            model_state=self.model.state_dict(),optimizer_state=self.optimizer.state_dict(),
            method_state=self._method_state(),history=self.history,python_rng=random.getstate(),
            numpy_rng=dict(bit_generator=rng[0],keys=torch.tensor(rng[1].astype(np.int64)),
                position=int(rng[2]),has_gauss=int(rng[3]),cached_gaussian=float(rng[4])),
            torch_cpu_rng=torch.get_rng_state(),shuffle_rng=self.generator.get_state(),
            torch_cuda_rng=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else []))

    def save_checkpoint(self,path,*,context=None):
        state = self.state_dict(context=context)
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        temporary = path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
        try:
            with temporary.open('xb') as stream:
                torch.save(state,stream);stream.flush();os.fsync(stream.fileno())
            if path.exists():
                raise FileExistsError(path)
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return path

    def load_checkpoint(self,path,*,expected_context=None):
        state = torch.load(Path(path),map_location='cpu',weights_only=True)
        if state.get('schema')!=SCHEMA or state.get('config')!=self._config():
            raise ValueError('Preference checkpoint configuration mismatch')
        if state.get('runtime')!=self.runtime:
            raise ValueError('Preference checkpoint source/runtime mismatch')
        if state.get('context')!=_json_value({} if expected_context is None else expected_context):
            raise ValueError('Preference checkpoint context mismatch')
        for name in ['completed_epochs','global_updates']:
            if type(state.get(name)) is not int or state[name]<0:
                raise ValueError('Invalid preference checkpoint counter')
        if len(state['history'])!=state['global_updates']:
            raise ValueError('Preference checkpoint history/counter mismatch')
        if self.device.type=='cuda' and len(state['torch_cuda_rng'])!=torch.cuda.device_count():
            raise ValueError('Checkpoint CUDA device count mismatch')
        self.model.load_state_dict(state['model_state'],strict=True)
        self.optimizer.load_state_dict(state['optimizer_state'])
        self._load_method_state(state['method_state'])
        self.completed_epochs=state['completed_epochs'];self.global_updates=state['global_updates']
        self.history=copy.deepcopy(state['history'])
        random.setstate(state['python_rng'])
        rng=state['numpy_rng']
        np.random.set_state((rng['bit_generator'],rng['keys'].numpy().astype(np.uint32),rng['position'],rng['has_gauss'],rng['cached_gaussian']))
        torch.set_rng_state(state['torch_cpu_rng']);self.generator.set_state(state['shuffle_rng'])
        if self.device.type=='cuda':
            torch.cuda.set_rng_state_all(state['torch_cuda_rng'])
        self._at_epoch_boundary=True
        return dict(completed_epochs=self.completed_epochs,global_updates=self.global_updates,context=state['context'])
