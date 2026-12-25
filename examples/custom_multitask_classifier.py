"""User-owned classification/Huber model using the documented public cores.

This file is a second editable user template, not a universal model registry.
It uses five inputs, a9-unit SiLU trunk, four-class and scalar heads, and SGD.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from libmoon.solver.gradient import FAMOCore, MGDAUBCore


class ClassifierRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(5,9),nn.SiLU())
        self.classes=nn.Linear(9,4)
        self.value=nn.Linear(9,1)
    def forward(self,x):
        if x.ndim!=2 or x.shape[1]!=5 or not torch.isfinite(x).all():
            raise ValueError('User model requires finite N x 5 inputs')
        hidden=self.shared(x)
        return self.classes(hidden),self.value(hidden).squeeze(-1)


def data():
    g=torch.Generator().manual_seed(208)
    x=torch.randn(64,5,generator=g)
    labels=torch.stack((x[:,0],x[:,1],-x[:,0],-x[:,1]),1).argmax(1)
    target=.5*x[:,2]+x[:,3].sin()
    return x,labels,target


def losses(model,x,labels,target):
    classification,value=model(x)
    # Floors are part of the FAMO loss/state definition, not gradient-neutral
    # method preprocessing. See CUSTOM_NEURAL_WORKFLOW.md for the distinction.
    return torch.stack((nn.functional.cross_entropy(classification,labels)+.02,
                        nn.functional.smooth_l1_loss(value,target)+.01))


def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.consume:
        saved=torch.load(a.consume,map_location='cpu',weights_only=True)
        if saved['schema']!='libmoon.external_classifier.model.v1':raise ValueError('Model schema differs')
        if a.inputs is None:raise ValueError('Independent input NPZ is required')
        with np.load(a.inputs,allow_pickle=False) as f:x=torch.tensor(f['x'],dtype=torch.float32)
        model=ClassifierRegressor();model.load_state_dict(saved['model']);model.eval()
        with torch.no_grad():classes,value=model(x)
        a.output.mkdir(parents=True,exist_ok=False)
        np.savez(a.output/'prediction.npz',class_logits=classes.numpy(),value=value.numpy())
        (a.output/'RESULT.json').write_text(json.dumps(dict(passed=True,updates=0,rows=len(x),labels_required=False)),encoding='utf8')
        return
    if a.steps<1:raise ValueError('Positive additional steps required')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0);model=ClassifierRegressor()
    optimizer=torch.optim.SGD(model.parameters(),lr=.01,momentum=.9)
    core=FAMOCore(2,device='cpu') if a.method=='famo' else MGDAUBCore()
    generator=torch.Generator().manual_seed(21);updates=0
    if a.checkpoint:
        state=copy.deepcopy(torch.load(a.checkpoint,map_location='cpu',weights_only=True))
        if state['method']!=a.method:raise ValueError('Method differs')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        generator.set_state(state['sampler']);updates=state['updates']
        if a.method=='famo':core.load_state_dict(state['core'])
    x,labels,target=data()
    for _ in range(a.steps):
        ids=torch.randperm(len(x),generator=generator)[:16]
        objective=losses(model,x[ids],labels[ids],target[ids])
        optimizer.zero_grad()
        if a.method=='famo':core.backward(objective,shared_parameters=list(model.shared.parameters()))
        else:
            shared=list(model.shared.parameters())
            jacobian=torch.stack([torch.cat([g.reshape(-1) for g in torch.autograd.grad(v,shared,retain_graph=True)]) for v in objective])
            weights=core.get_alpha(jacobian,objective.detach(),0).detach().to(objective)
            (weights*objective).sum().backward()
        optimizer.step()
        if a.method=='famo':
            with torch.no_grad():after=losses(model,x[ids],labels[ids],target[ids])
            core.update(after)
        updates+=1
    a.output.mkdir(parents=True,exist_ok=False)
    state=dict(method=a.method,model=model.state_dict(),optimizer=optimizer.state_dict(),
               core=core.state_dict() if a.method=='famo' else None,sampler=generator.get_state(),updates=updates)
    torch.save(state,a.output/'checkpoint.pt')
    torch.save(dict(schema='libmoon.external_classifier.model.v1',model=model.state_dict()),a.output/'model.pt')
    model.eval()
    with torch.no_grad():classes,value=model(x)
    np.savez(a.output/'probe.npz',x=x.numpy(),class_logits=classes.numpy(),value=value.numpy())
    (a.output/'RESULT.json').write_text(json.dumps(dict(passed=True,method=a.method,updates=updates,
        user_model='5input_9SiLU_4class_scalar',losses='cross_entropy+.02,smooth_l1+.01',
        optimizer='SGD_momentum.9',training_data='generated_interface_example')),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['mgda','famo'],default='mgda')
    p.add_argument('--steps',type=int,default=4);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--consume',type=Path);p.add_argument('--inputs',type=Path)
    main(p.parse_args())
