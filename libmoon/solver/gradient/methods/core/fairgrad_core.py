"""Supervised FairGrad core from OptMN-Lab/FairGrad b58bce810e57288f7bf2c4c9effb7133b856739a.

MIT, Copyright (c) 2024 OptMN-Lab. See third_party/FairGrad-LICENSE.txt.
This is the supervised least-squares path, not the repository's RL SGD path.
"""
import numpy as np
import torch
import time
from scipy.optimize import least_squares


class FairGradCore:
    core_name = 'FairGradCore'
    method_identity = 'fairgrad_shared_task_scaled_clip'

    def __init__(self, n_tasks=20, alpha=1.0, max_norm=1.0):
        if isinstance(n_tasks,bool) or not isinstance(n_tasks,int) or n_tasks<2:
            raise ValueError('FairGrad needs at least two tasks')
        if not np.isfinite(alpha) or alpha<=0 or not np.isfinite(max_norm) or max_norm<0:
            raise ValueError('FairGrad requires alpha>0 and max_norm>=0')
        self.n_tasks,self.alpha,self.max_norm=n_tasks,float(alpha),float(max_norm)
        self.updates=0;self.last_diagnostics=None

    def config(self):
        return dict(n_tasks=self.n_tasks,alpha=self.alpha,max_norm=self.max_norm,
            solver='scipy.optimize.least_squares',method='trf',jac='2-point',
            ftol=1e-8,xtol=1e-8,gtol=1e-8,initial_weights='uniform_1_over_tasks',
            weight_bounds='0_to_infinity',normalize_Gram=False,normalize_weights=False,
            shared_task_multiplier=self.n_tasks,private_semantics='raw_sum_of_task_losses')

    def get_gradient(self, jacobian):
        if (not isinstance(jacobian,torch.Tensor) or jacobian.ndim!=2
                or jacobian.shape[0]!=self.n_tasks or jacobian.shape[1]==0
                or jacobian.dtype not in (torch.float32,torch.float64)
                or not torch.isfinite(jacobian).all()):
            raise ValueError('Expected a finite float32/float64 task Jacobian')
        # Match the author's raw input-dtype Gram and uniform restart.
        columns=jacobian.T.contiguous()
        gram=columns.T.mm(columns).detach().cpu().numpy()
        if not np.isfinite(gram).all():raise FloatingPointError('Nonfinite FairGrad Gram')
        def residual(weights):
            return np.dot(gram,weights)-np.power(1/weights,1/self.alpha)
        result=least_squares(residual,np.ones(self.n_tasks)/self.n_tasks,bounds=(0,np.inf))
        if not result.success or not np.isfinite(result.x).all() or (result.x<=0).any():
            raise RuntimeError('FairGrad least-squares failed; no fallback')
        weights=torch.as_tensor(result.x,dtype=jacobian.dtype,device=jacobian.device)
        # The author multiplies by task count in overwrite_grad; no simplex
        # normalization or Jacobian normalization is part of this path.
        direction=(columns*weights[None,:]).sum(1)*self.n_tasks
        if not torch.isfinite(direction).all():raise FloatingPointError('Nonfinite FairGrad direction')
        self.updates+=1
        self.last_diagnostics=dict(fairgrad_weights=result.x.tolist(),
            fairgrad_weight_sum=float(result.x.sum()),fairgrad_alpha=self.alpha,
            least_squares_status=int(result.status),least_squares_nfev=int(result.nfev),
            least_squares_cost=float(result.cost),equation_residual_l2=float(np.linalg.norm(result.fun)),
            shared_task_multiplier=self.n_tasks,method_calls=self.updates)
        return direction

    def backward(self,losses,shared_parameters):
        """Match author task-by-task backward; keep accumulated private grads."""
        shared=list(shared_parameters)
        if losses.shape!=(self.n_tasks,):raise ValueError('Expected one loss per task')
        sizes=[p.numel() for p in shared]
        columns=losses.new_empty((sum(sizes),self.n_tasks))
        for task,loss in enumerate(losses):
            loss.backward(retain_graph=task<self.n_tasks-1)
            columns[:,task]=torch.cat([p.grad.detach().reshape(-1) if p.grad is not None
                                      else torch.zeros_like(p).reshape(-1) for p in shared])
            for p in shared:p.grad=None
        if columns.is_cuda:torch.cuda.synchronize(columns.device)
        start=time.perf_counter();direction=self.get_gradient(columns.T)
        if columns.is_cuda:torch.cuda.synchronize(columns.device)
        self.last_diagnostics['solver_seconds']=time.perf_counter()-start
        offset=0
        for p,size in zip(shared,sizes):
            p.grad=direction[offset:offset+size].reshape_as(p).clone();offset+=size
        self.clip_shared(shared)

    def clip_shared(self, parameters):
        if self.max_norm>0:
            norm=torch.nn.utils.clip_grad_norm_(parameters,self.max_norm)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite FairGrad shared norm')
            self.last_diagnostics['shared_preclip_grad_norm']=float(norm)

    def state_dict(self):
        return dict(schema='libmoon.fairgrad.supervised.v1',config=self.config(),updates=self.updates)

    def load_state_dict(self,state):
        if (not isinstance(state,dict) or state.get('schema')!='libmoon.fairgrad.supervised.v1'
                or state.get('config')!=self.config()):raise ValueError('FairGrad schema/config mismatch')
        count=state.get('updates')
        if isinstance(count,bool) or not isinstance(count,int) or count<0:raise ValueError('Invalid FairGrad counter')
        self.updates=count;self.last_diagnostics=None
