"""Balanced known-task image training using existing LS/MGDA/PCGrad/FAMO cores."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch
from torch.nn import functional as F

from libmoon.model.cifar100 import CIFAR100MultiHead
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.solver.gradient.methods.core.pcgrad_core import PCGradCore
from libmoon.solver.gradient.methods.core.famo_core import FAMOCore
from libmoon.solver.gradient.methods.core.fairgrad_core import FairGradCore
from libmoon.solver.gradient.methods.core.cagrad_core import CAGradCore
from libmoon.solver.gradient.methods.core.nash_mtl_core import NashMTLCore
from libmoon.solver.gradient.methods.core.sdmgrad_core import SDMGradCore
from libmoon.model.mtl_sampling import AuxiliaryBatchSampler

METHODS = ('ls', 'shared_parameter_mgda_legacy', 'pcgrad_shared_sum', 'famo_loss_state_shared_clip',
           'fairgrad_shared_task_scaled_clip', 'cagrad_shared_task_scaled',
           'nashmtl_weighted_private_shared_clip', 'sdmgrad_three_sample_independent_shared_clip')


def cpu_state(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k:cpu_state(v) for k,v in value.items()}
    if isinstance(value, list): return [cpu_state(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_state(v) for v in value)
    return copy.deepcopy(value)


def tensor_digest(state):
    digest = hashlib.sha256()
    for name, tensor in state.items():
        a = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode()+b'\0'+str(a.dtype).encode()+b'\0')
        digest.update(json.dumps(list(a.shape)).encode()+b'\0'+a.tobytes())
    return digest.hexdigest()


def canonical_method(method):
    value = dict(mgda=METHODS[1], pcgrad=METHODS[2], famo=METHODS[3],fairgrad=METHODS[4],
                 cagrad=METHODS[5], nashmtl=METHODS[6], nash_mtl=METHODS[6],sdmgrad=METHODS[7]).get(method, method)
    if value not in METHODS: raise ValueError('Unknown image MTL method')
    return value


def task_losses(model, x, task_ids, labels):
    output = model(x, task_ids)
    values = []
    for task in range(model.n_tasks):
        mask = task_ids == task
        if not mask.any(): raise ValueError('Every training step needs observations for every task')
        values.append(F.cross_entropy(output[mask], labels[mask]))
    return torch.stack(values)


class CIFAR100Trainer:
    """One update per balanced batch, resumable only at complete epoch boundaries.

    LS averages task CE. MGDA combines shared gradients and weights private CE.
    PCGrad sums projected shared gradients and keeps raw private CE gradients.
    FAMO uses its own loss/state objective with shared-only clipping and reuses
    the identical augmented batch in a second train-mode no-grad forward.
    """
    def __init__(self, method='ls', seed=20, *, device='cpu', per_task_batch=10,
                 learning_rate=.001, n_tasks=20, model=None, cagrad_alpha=.5, cagrad_rescale=1,
                 nash_update_weights_every=1, nash_optim_niter=20, nash_numerical_policy='soc_domain_safe',
                 sdmgrad_lambda=.3, sdmgrad_niter=20,
                 sdmgrad_core_precision='float64'):
        self.method = canonical_method(method)
        if isinstance(seed,bool) or not isinstance(seed,int) or not 0 <= seed < 2**32:
            raise ValueError('seed must be an integer in [0,2**32)')
        if isinstance(per_task_batch,bool) or not isinstance(per_task_batch,int) or per_task_batch<1:
            raise ValueError('per_task_batch must be a positive integer')
        if not np.isfinite(learning_rate) or learning_rate<=0: raise ValueError('Invalid learning rate')
        self.seed,self.per_task_batch,self.learning_rate = seed,per_task_batch,float(learning_rate)
        self.device = torch.device(device)
        if self.device.type not in ('cpu','cuda'): raise ValueError('Only CPU/CUDA supported')
        # Canonicalize the device index without changing existing FAMO semantics.
        if self.device.type=='cuda' and self.device.index is None:
            self.device = torch.device('cuda',torch.cuda.current_device())
        random.seed(seed);np.random.seed(seed);torch.random.default_generator.manual_seed(seed)
        if self.device.type=='cuda': torch.cuda.manual_seed_all(seed)
        self.model = (CIFAR100MultiHead(n_tasks=n_tasks) if model is None else model).float().to(self.device)
        if self.model.n_tasks != n_tasks: raise ValueError('Model/task count mismatch')
        self.n_tasks=n_tasks
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=self.learning_rate)
        self.core=(PCGradCore(seed) if self.method==METHODS[2] else
                   FAMOCore(n_tasks,self.device) if self.method==METHODS[3] else
                   FairGradCore(n_tasks) if self.method==METHODS[4] else
                   CAGradCore(n_tasks, alpha=cagrad_alpha, rescale=cagrad_rescale) if self.method==METHODS[5] else
                   NashMTLCore(n_tasks, update_weights_every=nash_update_weights_every,
                               optim_niter=nash_optim_niter, numerical_policy=nash_numerical_policy) if self.method==METHODS[6] else
                   SDMGradCore(n_tasks, lamda=sdmgrad_lambda, niter=sdmgrad_niter,
                               core_precision=sdmgrad_core_precision) if self.method==METHODS[7] else None)
        self.task_generators=[torch.Generator().manual_seed(seed*1009+t) for t in range(n_tasks)]
        self.augmentation_generator=torch.Generator().manual_seed(seed+2147483647)
        self.completed_epochs=self.global_updates=0
        self._at_epoch_boundary=True
        if self.method==METHODS[7]:
            self.auxiliary_sampler=AuxiliaryBatchSampler(seed)
            self.auxiliary_augmentation_generators=[torch.Generator().manual_seed(seed+3147483647+i)
                                                    for i in range(2)]

    def config(self):
        result=dict(method=self.method,seed=self.seed,per_task_batch=self.per_task_batch,
            learning_rate=self.learning_rate,n_tasks=self.n_tasks,architecture=self.model.architecture,
            n_classes=self.model.n_classes,device_type=self.device.type,dtype='float32',
            optimizer=dict(name='Adam',betas=[.9,.999],eps=1e-8,weight_decay=0),
            data_order='independent_task_permutation',augmentation='zero_pad4_crop32_flip.5.v1')
        if self.method==METHODS[3]: result['famo']=self.core.config()
        if self.method==METHODS[4]: result['fairgrad']=self.core.config()
        if self.method==METHODS[5]: result['cagrad']=self.core.config()
        if self.method==METHODS[6]: result['nashmtl']=self.core.config()
        if self.method==METHODS[7]:
            result['sdmgrad']=self.core.config()
            result['auxiliary_sampling']=self.auxiliary_sampler.config()
        return result

    def step(self,x,task_ids,labels,*,auxiliary_batches=None):
        """Run one complete model/method cycle; no missing-task zero filling."""
        self._at_epoch_boundary=False
        self.model.train();self.optimizer.zero_grad(set_to_none=True)
        x=x.to(self.device);task_ids=task_ids.to(self.device);labels=labels.to(self.device)
        losses=task_losses(self.model,x,task_ids,labels)
        if not torch.isfinite(losses).all(): raise FloatingPointError('Nonfinite task loss')
        shared=list(self.model.shared.parameters()); solver_seconds=0.; jacobian_calls=0
        if self.method==METHODS[4]:
            self.core.backward(losses,shared)
            jacobian_calls=1;solver_seconds=self.core.last_diagnostics['solver_seconds']
        elif self.method==METHODS[6]:
            self.core.backward(losses,shared)
            jacobian_calls=1;solver_seconds=self.core.last_diagnostics['solver_seconds']
        elif self.method==METHODS[7]:
            if auxiliary_batches is None or len(auxiliary_batches)!=2:
                raise ValueError('SDMGrad requires two auxiliary batches')
            triplet=[losses]
            for ax,at,ay in auxiliary_batches:
                triplet.append(task_losses(self.model,ax.to(self.device),at.to(self.device),ay.to(self.device)))
            self.core.backward(torch.stack(triplet),shared)
            jacobian_calls=3;solver_seconds=self.core.last_diagnostics['solver_seconds']
        elif self.method==METHODS[3]:
            self.core.backward(losses,shared_parameters=shared)
        else:
            if self.method==METHODS[0]: alpha=losses.new_full((self.n_tasks,),1/self.n_tasks)
            else:
                gradients=[torch.autograd.grad(v,shared,retain_graph=True) for v in losses]
                jacobian=torch.stack([torch.cat([g.detach().reshape(-1) for g in row]) for row in gradients])
                jacobian_calls=1
                if self.device.type=='cuda':torch.cuda.synchronize(self.device)
                start=time.perf_counter()
                if self.method in (METHODS[2],METHODS[5]): direction=self.core.get_gradient(jacobian)
                else:alpha=solve_mgda(jacobian).detach().to(losses)
                if self.device.type=='cuda':torch.cuda.synchronize(self.device)
                solver_seconds=time.perf_counter()-start
            if self.method in (METHODS[2],METHODS[5]):
                losses.sum().backward();offset=0
                for parameter in shared:
                    count=parameter.numel();parameter.grad=direction[offset:offset+count].reshape_as(parameter).clone();offset+=count
                if offset!=direction.numel():raise RuntimeError('Shared parameter layout mismatch')
            else:
                if not torch.isfinite(alpha).all() or (alpha<0).any() or abs(float(alpha.sum())-1)>1e-6:
                    raise FloatingPointError('Invalid simplex weights')
                (alpha*losses).sum().backward()
        if any(v.grad is None or not torch.isfinite(v.grad).all() for v in self.model.parameters()):
            raise FloatingPointError('Missing/nonfinite parameter gradient')
        self.optimizer.step()
        if self.method==METHODS[3]:
            with torch.no_grad(): self.core.update(task_losses(self.model,x,task_ids,labels))
        self.global_updates+=1
        if any(not torch.isfinite(v).all() for v in self.model.parameters()):raise FloatingPointError('Nonfinite model')
        result=dict(global_update=self.global_updates,task_losses=losses.detach().cpu().tolist(),
            method_identity=self.method,device=str(self.device),solver_seconds=solver_seconds,
            jacobian_calls=jacobian_calls,model_forwards=3 if self.method==METHODS[7] else 2 if self.method==METHODS[3] else 1,
            model_backwards=3*self.n_tasks if self.method==METHODS[7] else self.n_tasks if self.method==METHODS[4] else 1,
            task_gradient_reverse_calls=jacobian_calls*self.n_tasks)
        if self.method in (METHODS[2],METHODS[3],METHODS[4],METHODS[5],METHODS[6],METHODS[7]):result.update(self.core.last_diagnostics)
        else:result['alpha']=alpha.detach().cpu().tolist()
        return result

    def train_epoch(self,dataset,*,on_update=None):
        if not self._at_epoch_boundary:raise RuntimeError('Restore an epoch checkpoint after an interrupted epoch')
        if dataset.split!='train' or dataset.n_tasks!=self.n_tasks:raise ValueError('Expected matching training tasks')
        count=len(dataset.task_indices[0])
        if count%self.per_task_batch:raise ValueError('Task counts must divide per_task_batch; no implicit oversampling')
        self._at_epoch_boundary=False
        orders=[indices[torch.randperm(len(indices),generator=g).numpy()]
                for indices,g in zip(dataset.task_indices,self.task_generators)]
        order_hash=hashlib.sha256();augmentation_hash=hashlib.sha256();loss_total=np.zeros(self.n_tasks)
        steps=count//self.per_task_batch;solver_seconds=0.;initial=self.global_updates
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        start=time.perf_counter()
        auxiliary_hashes=[hashlib.sha256(),hashlib.sha256()]
        auxiliary_augmentation_hashes=[hashlib.sha256(),hashlib.sha256()]
        for batch_index in range(steps):
            begin=batch_index*self.per_task_batch;end=begin+self.per_task_batch
            indices=np.concatenate([o[begin:end] for o in orders])
            order_hash.update(dataset.source_indices[indices].astype('<i8',copy=False).tobytes())
            augmentation_hash.update(self.augmentation_generator.get_state().numpy().tobytes())
            x,t,y=dataset.batch(indices,augment=True,generator=self.augmentation_generator)
            auxiliary_batches=None
            if self.method==METHODS[7]:
                auxiliary_batches=[]
                for stream in range(2):
                    selected=np.concatenate([v[self.auxiliary_sampler.choose(len(v),self.per_task_batch,stream)]
                                             for v in dataset.task_indices])
                    auxiliary_hashes[stream].update(dataset.source_indices[selected].astype('<i8',copy=False).tobytes())
                    gen=self.auxiliary_augmentation_generators[stream]
                    auxiliary_augmentation_hashes[stream].update(gen.get_state().numpy().tobytes())
                    auxiliary_batches.append(dataset.batch(selected,augment=True,generator=gen))
            event=self.step(x,t,y,auxiliary_batches=auxiliary_batches)
            event.update(epoch=self.completed_epochs+1,batch_index=batch_index,sample_count=len(indices))
            if self.method==METHODS[7]:event.update(primary_sample_count=len(indices),auxiliary_sample_count=2*len(indices))
            solver_seconds+=event['solver_seconds'];loss_total+=event['task_losses']
            if on_update:on_update(event)
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        seconds=time.perf_counter()-start
        self.completed_epochs+=1;self._at_epoch_boundary=True
        result=dict(epoch=self.completed_epochs,global_updates=self.global_updates,new_updates=self.global_updates-initial,
            sample_count=len(dataset),samples_per_task=count,task_losses=(loss_total/steps).tolist(),
            batch_order_sha256=order_hash.hexdigest(),augmentation_stream_sha256=augmentation_hash.hexdigest(),
            training_seconds=seconds,solver_seconds=solver_seconds,
            model_forwards=steps*(3 if self.method==METHODS[7] else 2 if self.method==METHODS[3] else 1),
            task_optimizer_updates=steps if self.method==METHODS[3] else 0,
            task_gradient_reverse_calls=steps*self.n_tasks*(3 if self.method==METHODS[7] else 1)
            if self.method in (METHODS[1],METHODS[2],METHODS[4],METHODS[5],METHODS[6],METHODS[7]) else 0)
        if self.method==METHODS[7]:
            result.update(auxiliary_sample_count=2*len(dataset),total_sample_count=3*len(dataset),
                          auxiliary_order_sha256=[value.hexdigest() for value in auxiliary_hashes],
                          auxiliary_augmentation_sha256=[value.hexdigest() for value in auxiliary_augmentation_hashes])
        return result

    def state_dict(self,context=None):
        if not self._at_epoch_boundary:raise RuntimeError('Checkpoint requires a complete epoch')
        npstate=np.random.get_state()
        result=dict(schema='libmoon.cifar100.epoch.v1',config=self.config(),context=json.loads(json.dumps(context or {},allow_nan=False)),
            completed_epochs=self.completed_epochs,global_updates=self.global_updates,
            model_state=cpu_state(self.model.state_dict()),optimizer_state=cpu_state(self.optimizer.state_dict()),
            task_rngs=[g.get_state().clone() for g in self.task_generators],
            augmentation_rng=self.augmentation_generator.get_state().clone(),
            python_rng=random.getstate(),numpy_rng=dict(bit_generator=npstate[0],keys=torch.tensor(npstate[1].astype(np.int64)),
                position=int(npstate[2]),has_gauss=int(npstate[3]),cached_gaussian=float(npstate[4])),
            torch_cpu_rng=torch.get_rng_state().clone(),
            torch_cuda_rng=[x.cpu().clone() for x in torch.cuda.get_rng_state_all()] if self.device.type=='cuda' else [])
        if self.core is not None:result['method_state']=cpu_state(self.core.state_dict())
        if self.method==METHODS[7]:
            result['auxiliary_sampler']=self.auxiliary_sampler.state_dict()
            result['auxiliary_augmentation_rngs']=[g.get_state().clone() for g in self.auxiliary_augmentation_generators]
        return result

    def save_checkpoint(self,path,*,context=None):
        state=self.state_dict(context);path=Path(path)
        if path.exists():raise FileExistsError('Refusing to overwrite checkpoint')
        path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        with temporary.open('xb') as stream:torch.save(state,stream);stream.flush();os.fsync(stream.fileno())
        temporary.replace(path);return path

    def load_checkpoint(self,path,*,expected_context=None):
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state.get('schema')!='libmoon.cifar100.epoch.v1' or state.get('config')!=self.config():
            raise ValueError('Checkpoint schema/config mismatch')
        if state.get('context')!=(expected_context or {}):raise ValueError('Checkpoint context mismatch')
        if len(state['task_rngs'])!=self.n_tasks:raise ValueError('Task RNG count mismatch')
        if self.core is not None:self.core.load_state_dict(state['method_state'])
        if self.method==METHODS[7]:
            self.auxiliary_sampler.load_state_dict(state['auxiliary_sampler'])
            if len(state['auxiliary_augmentation_rngs'])!=2:raise ValueError('Auxiliary augmentation RNG mismatch')
            for generator,value in zip(self.auxiliary_augmentation_generators,state['auxiliary_augmentation_rngs']):
                generator.set_state(value)
        self.model.load_state_dict(state['model_state'],strict=True);self.optimizer.load_state_dict(state['optimizer_state'])
        for name in ['completed_epochs','global_updates']:
            if isinstance(state[name],bool) or not isinstance(state[name],int) or state[name]<0:raise ValueError('Invalid counters')
            setattr(self,name,state[name])
        if self.method==METHODS[3] and self.core.updates!=self.global_updates:raise ValueError('FAMO count mismatch')
        if self.method==METHODS[4] and self.core.updates!=self.global_updates:raise ValueError('FairGrad count mismatch')
        if self.method==METHODS[5] and self.core.updates!=self.global_updates:raise ValueError('CAGrad count mismatch')
        if self.method in (METHODS[6],METHODS[7]) and self.core.updates!=self.global_updates:raise ValueError('Method count mismatch')
        for g,v in zip(self.task_generators,state['task_rngs']):g.set_state(v)
        self.augmentation_generator.set_state(state['augmentation_rng'])
        random.setstate(state['python_rng']);n=state['numpy_rng']
        np.random.set_state((n['bit_generator'],n['keys'].numpy().astype(np.uint32),n['position'],n['has_gauss'],n['cached_gaussian']))
        torch.set_rng_state(state['torch_cpu_rng'])
        if self.device.type=='cuda':
            if len(state['torch_cuda_rng'])!=torch.cuda.device_count():raise ValueError('CUDA RNG count mismatch')
            torch.cuda.set_rng_state_all(state['torch_cuda_rng'])
        self._at_epoch_boundary=True
        return dict(completed_epochs=self.completed_epochs,global_updates=self.global_updates)
