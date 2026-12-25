"""Paired initialization and independent shuffle/preference streams for tabular experiments.

This is an experiment adapter around the existing complete M1/rank-5 network,
not a replacement public training API. It never reads validation/test data.
"""
import hashlib
import numpy as np
import torch

from libmoon.model.lora_model import TabularLoRANetwork
from libmoon.util.scalarization import mtche


def initialized_network(input_dim,seed,device='cpu'):
    # Model initialization is on CPU; do not reseed CUDA/global NumPy streams.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        old_dtype=torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            model=TabularLoRANetwork(input_dim)
        finally:
            torch.set_default_dtype(old_dtype)
    return model.to(device)


def epoch_schedule(rows,batch_size,seed,epoch):
    if any(type(v) is not int for v in [rows,batch_size,seed,epoch]) or min(rows,batch_size)<1 or min(seed,epoch)<0:
        raise ValueError('Integer positive sizes and nonnegative seed/epoch required')
    shuffle=np.random.default_rng(np.random.SeedSequence([seed,0,epoch]))
    preference=np.random.default_rng(np.random.SeedSequence([seed,1,epoch]))
    permutation=shuffle.permutation(rows)
    batches=[permutation[start:start+batch_size] for start in range(0,rows,batch_size)]
    prefs=preference.dirichlet([1.,1.],size=len(batches))
    return batches,prefs


def parameter_digest(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        array=value.detach().cpu().contiguous().numpy()
        digest.update(name.encode());digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode());digest.update(array.tobytes())
    return digest.hexdigest()


def train_epoch(model,optimizer,dataset,objectives,*,seed,epoch,batch_size=128,fixed_preference=None,on_batch=None):
    if len(objectives)!=2:raise ValueError('Two declared objectives required')
    device=next(model.parameters()).device
    if any(p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('Tabular protocol requires float32')
    batches,preferences=epoch_schedule(len(dataset.x),batch_size,seed,epoch)
    if fixed_preference is not None:
        fixed=np.asarray(fixed_preference,dtype=np.float64)
        if fixed.shape!=(2,) or not np.isfinite(fixed).all() or np.any(fixed<=0) or not np.isclose(fixed.sum(),1):
            raise ValueError('Fixed preference must be a strictly positive simplex pair')
        preferences=np.tile(fixed,(len(batches),1))
    model.train()
    losses=[];scalar_losses=[];rows=[];sizes=[];used=[]
    for batch,pref in zip(batches,preferences):
        positions=torch.as_tensor(batch,dtype=torch.long)
        x=dataset.x[positions].to(device=device,dtype=torch.float32)
        labels=dataset.y[positions].to(device)
        groups=dataset.s[positions].to(device)
        preference=torch.as_tensor(pref,dtype=torch.float32,device=device)
        optimizer.zero_grad(set_to_none=True)
        logits=model(x,preference)['logits']
        values=torch.stack([obj(logits,labels=labels,sensible_attribute=groups) for obj in objectives])
        loss=mtche(values[None],preference[None]).sum()
        if not torch.isfinite(values).all() or not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training objective before optimizer update')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite gradient before optimizer update')
        optimizer.step()
        losses.append(values.detach().cpu().numpy())
        scalar_losses.append(float(loss.detach().cpu()))
        rows.extend(np.asarray(dataset.row_indices)[batch].tolist())
        sizes.append(len(batch));used.append(preference.detach().cpu().numpy())
        if on_batch is not None:
            on_batch(dict(row_indices=np.asarray(dataset.row_indices)[batch].copy(),
                          preference=used[-1].copy(),objectives=losses[-1].copy(),scalar_loss=scalar_losses[-1]))
    return dict(epoch=epoch,seed=seed,mode='random_preference' if fixed_preference is None else 'fixed_preference',
                training_examples=len(rows),optimizer_updates=len(batches),backward_calls=len(batches),
                batch_rows=np.asarray(sizes,dtype=np.int64),row_indices=np.asarray(rows,dtype=np.int64),
                preferences=np.stack(used),objectives=np.stack(losses),scalar_losses=np.asarray(scalar_losses),
                parameter_sha256=parameter_digest(model))
