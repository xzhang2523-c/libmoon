"""Recoverable image PSL with the inherited HyperNet/LeNetTarget backbone.

LS/Tche use simplex weights. HV1 uses the published angular sampler and the
existing author-variant radial loss. These are common-backbone adaptations;
ordinary independent MultiMNIST task models are different experiments.
"""
from pathlib import Path
import copy, hashlib, random
import numpy as np
import torch
from torch.nn import functional as F

from libmoon.model.hypernet import HyperNet, LeNetTarget
from libmoon.solver.psl.hv1_workflow import hv1_loss, sample_angular_directions
from libmoon.util.constant import get_agg_func
from .image_checkpoint_contract import execution_contract, require_training_contract


def _cpu(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().clone()
    if isinstance(x, dict): return {k:_cpu(v) for k,v in x.items()}
    if isinstance(x, list): return [_cpu(v) for v in x]
    if isinstance(x, tuple): return tuple(_cpu(v) for v in x)
    return copy.deepcopy(x)


def scalar_loss(losses, conditions, method, reference=(3.,3.)):
    """N x 2 minibatch CE values, with the method's own condition semantics."""
    if losses.ndim != 2 or losses.shape[1] != 2 or not torch.isfinite(losses).all():
        raise ValueError('Finite N x 2 task losses required')
    c=torch.as_tensor(conditions,dtype=losses.dtype,device=losses.device)
    if c.shape != losses.shape or not torch.isfinite(c).all() or (c<=0).any():
        raise ValueError('Positive finite N x 2 conditions required')
    if method=='hv1':return hv1_loss(losses,c,reference,variant='author')
    if method not in ('ls','tche') or not torch.allclose(c.sum(1),torch.ones(len(c),device=c.device),atol=1e-6,rtol=0):
        raise ValueError('LS/Tche require simplex weights')
    return get_agg_func(method)(losses,c).mean()


class MultiMNISTPSL:
    """One conditional network with complete update-boundary recovery.

    Images have the author's 1 x 36 x 36 layout. Pixel scaling is explicit.
    An epoch owns one CPU permutation, saved with its cursor. Model, Adam,
    condition sampler and all numerical RNGs are saved at committed updates.
    """
    def __init__(self, method, seed, *, device='cpu', batch_size=128,
                 learning_rate=1e-4, conditions_per_update=1, pixel_scale=1/255,
                 reference=(3.,3.), ray_hidden_dim=100, target_hidden_dim=50):
        if method not in ('ls','tche','hv1'): raise ValueError('Unknown image PSL method')
        if type(seed) is not int or not 0<=seed<2**32:raise ValueError('Invalid seed')
        if any(type(v) is not int or v<1 for v in (batch_size,conditions_per_update,ray_hidden_dim,target_hidden_dim)):
            raise ValueError('Positive integer batch and network dimensions required')
        if not np.isfinite(learning_rate) or learning_rate<=0 or not np.isfinite(pixel_scale) or pixel_scale<=0:
            raise ValueError('Positive finite learning rate and input scale required')
        ref=np.asarray(reference,dtype=float)
        if ref.shape!=(2,) or not np.isfinite(ref).all():raise ValueError('Finite two-objective reference required')
        self.device=torch.device(device)
        if self.device.type not in ('cpu','cuda'):raise ValueError('CPU/CUDA required')
        self.config=dict(method=method,seed=seed,batch_size=batch_size,learning_rate=float(learning_rate),
            conditions_per_update=conditions_per_update,pixel_scale=float(pixel_scale),reference=ref.tolist(),
            ray_hidden_dim=ray_hidden_dim,target_hidden_dim=target_hidden_dim,
            architecture='inherited_HyperNet_LeNetTarget_kernels9_5',dtype='float32',
            optimizer='Adam',betas=[.9,.999],eps=1e-8,weight_decay=0.,gradient_clipping=None,
            condition_semantics='angular_component_clip_0.01_0.99' if method=='hv1' else 'positive_simplex',
            HV1_variant='author' if method=='hv1' else None)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if self.device.type=='cuda':torch.cuda.manual_seed_all(seed)
        self.model=HyperNet(kernel_size=(9,5),ray_hidden_dim=ray_hidden_dim,target_hidden_dim=target_hidden_dim).float().to(self.device)
        self.target=LeNetTarget(kernel_size=(9,5),target_hidden_dim=target_hidden_dim).to(self.device)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=learning_rate)
        self.order_generator=torch.Generator(device='cpu').manual_seed(seed)
        self.condition_random=np.random.RandomState((seed+100000) % 2**32)
        self.completed_updates=0;self.completed_epochs=0;self.sample_visits=0
        self.permutation=None;self.cursor=0;self.failed=False;self.inference_only=False
        self._bind_execution_contract()

    def _bind_execution_contract(self):
        self._execution_contract=execution_contract(self.config['method'],self.device)
        self._core_options=copy.deepcopy(self._execution_contract['core'])

    def sample_conditions(self):
        n=self.config['conditions_per_update']
        if self.config['method']=='hv1':return sample_angular_directions(self.condition_random,n,2)
        return torch.from_numpy(self.condition_random.dirichlet((1.,1.),n).astype('float32'))

    def _images(self,x):
        x=torch.as_tensor(x,device=self.device,dtype=torch.float32)
        if x.ndim==3:x=x.unsqueeze(1)
        if x.ndim!=4 or tuple(x.shape[1:])!=(1,36,36) or not torch.isfinite(x).all():
            raise ValueError('Finite N x 1 x 36 x 36 images required')
        return x*self.config['pixel_scale']

    def logits(self,images,condition):
        self.model.eval();self.target.eval()
        condition=torch.as_tensor(condition,dtype=torch.float32,device=self.device)
        with torch.no_grad():return [v.cpu() for v in self.target(self._images(images),self.model(condition))]

    def train_batch(self,images,labels,*,conditions=None):
        if self.failed or self.inference_only:raise RuntimeError('Restore a committed training checkpoint')
        try:
            x=self._images(images);y=torch.as_tensor(labels,dtype=torch.long,device=self.device)
            if y.shape!=(len(x),2) or not len(x) or (y<0).any() or (y>9).any():raise ValueError('N x 2 labels in0..9 required')
            rays=(self.sample_conditions() if conditions is None else torch.as_tensor(conditions)).to(self.device)
            if rays.ndim!=2 or rays.shape[1]!=2 or not len(rays):raise ValueError('Nonempty N x 2 conditions required')
            self.model.train();self.target.train();self.optimizer.zero_grad(set_to_none=True)
            loss_vectors=[];scalar=0.
            # Each summand is independent. Accumulate gradients without retaining
            # all condition-specific convolution graphs in GPU memory.
            for ray in rays:
                z=self.target(x,self.model(ray));v=torch.stack([F.cross_entropy(z[j],y[:,j]) for j in range(2)])
                loss=scalar_loss(v[None],ray[None],self.config['method'],self.config['reference'])/len(rays)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite image PSL loss')
                loss.backward();scalar+=float(loss.detach());loss_vectors.append(v.detach().cpu().tolist())
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):raise FloatingPointError('Nonfinite image PSL gradient')
            self.optimizer.step()
            if any(not torch.isfinite(p).all() for p in self.model.parameters()):raise FloatingPointError('Nonfinite image PSL parameter')
        except Exception:
            self.failed=True;raise
        self.completed_updates+=1;self.sample_visits+=len(x)
        return dict(updates=self.completed_updates,loss=scalar,task_losses=loss_vectors,
            conditions=rays.detach().cpu().tolist(),samples=len(x),
            classifier_sample_forwards=len(x)*len(rays),backward_calls=len(rays))

    def begin_epoch(self,n):
        if self.permutation is None:
            if type(n) is not int or n<1:raise ValueError('Nonempty dataset required')
            self.permutation=torch.randperm(n,generator=self.order_generator)
        elif len(self.permutation)!=n:raise ValueError('Training dataset length changed')

    def train_dataset_step(self,dataset):
        self.begin_epoch(len(dataset))
        indices=self.permutation[self.cursor:self.cursor+self.config['batch_size']]
        batch=[dataset[int(i)] for i in indices]
        x=torch.stack([b['data'] for b in batch]);y=torch.stack([torch.as_tensor([b['labels_l'],b['labels_r']]) for b in batch])
        result=self.train_batch(x,y);self.cursor+=len(indices)
        result['indices']=indices.tolist()
        if self.cursor==len(self.permutation):
            result['epoch_order_sha256']=hashlib.sha256(self.permutation.numpy().astype('<i8').tobytes()).hexdigest()
            self.completed_epochs+=1;self.permutation=None;self.cursor=0
        result.update(epochs=self.completed_epochs,cursor=self.cursor)
        return result

    def state_dict(self):
        if self.failed or self.inference_only:raise RuntimeError('Only committed training states can be saved')
        nr=self.condition_random.get_state()
        rng=dict(torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state(self.device) if self.device.type=='cuda' else None,
            numpy_name=nr[0],numpy_keys=torch.from_numpy(nr[1].astype('int64')),numpy_pos=int(nr[2]),numpy_has_gauss=int(nr[3]),numpy_gauss=float(nr[4]),python=random.getstate())
        require_training_contract(self._execution_contract,self.config['method'],self.device)
        return _cpu(dict(schema='libmoon.multimnist_psl.v2',config=self.config,device_type=self.device.type,
            execution_contract=self._execution_contract,
            model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),rng=rng,
            order_generator=self.order_generator.get_state(),permutation=self.permutation,cursor=self.cursor,
            updates=self.completed_updates,epochs=self.completed_epochs,sample_visits=self.sample_visits))

    def save(self,path,*,context=None):
        state=self.state_dict();state['context']=copy.deepcopy(context)
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
        torch.save(state,tmp);tmp.replace(path)

    @classmethod
    def load(cls,path,*,device='cpu',inference_only=False,expected_context=None):
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state.get('schema') not in ('libmoon.multimnist_psl.v1','libmoon.multimnist_psl.v2'):
            raise ValueError('Unsupported image PSL checkpoint')
        if expected_context is not None and state.get('context')!=expected_context:raise ValueError('Dataset/protocol context changed')
        if not inference_only and state['device_type']!=torch.device(device).type:raise ValueError('Training continuation requires the same device type')
        if not inference_only:
            require_training_contract(state.get('execution_contract'),state['config']['method'],device)
        c=state['config'];keys=['batch_size','learning_rate','conditions_per_update','pixel_scale','reference','ray_hidden_dim','target_hidden_dim']
        out=cls(c['method'],c['seed'],device=device,**{k:c[k] for k in keys})
        if out.config!=c:raise ValueError('Image PSL numerical configuration changed')
        out.model.load_state_dict(state['model']);out.optimizer.load_state_dict(state['optimizer'])
        out.order_generator.set_state(state['order_generator']);out.permutation=state['permutation'];out.cursor=state['cursor']
        out.completed_updates=state['updates'];out.completed_epochs=state['epochs'];out.sample_visits=state['sample_visits']
        r=state['rng'];out.condition_random.set_state((r['numpy_name'],r['numpy_keys'].numpy().astype('uint32'),r['numpy_pos'],r['numpy_has_gauss'],r['numpy_gauss']))
        random.setstate(r['python']);torch.set_rng_state(r['torch_cpu'])
        if out.device.type=='cuda' and not inference_only:torch.cuda.set_rng_state(r['torch_cuda'],out.device)
        out.inference_only=inference_only
        return out
