import copy
import numpy as np
import pytest
import torch

from libmoon.model.image_capacity import make_capacity_model, capacity_report
from libmoon.solver.gradient.methods.core.cagrad_core import CAGradCore


@pytest.mark.parametrize('tasks', [2, 3, 20])
def test_cagrad_parallel_gradients_and_zero(tasks):
    core = CAGradCore(tasks)
    j = torch.tensor([[1., 2., -1.]] * tasks, dtype=torch.float64)
    g = core.get_gradient(j)
    assert torch.isfinite(g).all() and torch.dot(g, j[0]) > 0
    assert core.last_diagnostics['solver_success']
    assert abs(sum(core.last_diagnostics['weights']) - 1) < 1e-7
    torch.testing.assert_close(CAGradCore(tasks).get_gradient(torch.zeros_like(j)), torch.zeros(3,dtype=j.dtype))


def test_cagrad_private_gradients_and_config_state():
    torch.manual_seed(7)
    shared = torch.nn.Linear(3, 4).double()
    heads = torch.nn.ModuleList([torch.nn.Linear(4, 1).double() for _ in range(3)])
    x = torch.randn(5, 3, dtype=torch.float64)
    losses = torch.stack([(head(shared(x)) - i).square().mean() for i,head in enumerate(heads)])
    private = list(heads.parameters())
    reference = torch.autograd.grad(losses.sum(), private, retain_graph=True)
    j = torch.stack([torch.cat([g.flatten() for g in torch.autograd.grad(v, list(shared.parameters()),retain_graph=True)]) for v in losses])
    expected = CAGradCore(3).get_gradient(j)
    core = CAGradCore(3)
    core.backward(losses, shared.parameters())
    for p, g in zip(private, reference):
        torch.testing.assert_close(p.grad, g, rtol=0, atol=0)
    torch.testing.assert_close(torch.cat([p.grad.flatten() for p in shared.parameters()]),expected)
    restored = CAGradCore(3);restored.load_state_dict(copy.deepcopy(core.state_dict()))
    assert restored.updates == 1
    torch.testing.assert_close(restored.get_gradient(j),core.get_gradient(j),rtol=0,atol=0)
    with pytest.raises(ValueError,match='configuration'):
        CAGradCore(3,alpha=.4).load_state_dict(core.state_dict())


@pytest.mark.parametrize('dataset,width,count',[
    ('multimnist',.5,8465),('multimnist',1.,31910),('multimnist',2.,123800),
    ('cifar20',1.,300804),
])
def test_capacity_parameters_and_state_reload(dataset,width,count):
    model=make_capacity_model(dataset,width)
    report=capacity_report(model)
    assert report['total_parameters']==count
    assert report['total_parameters']==report['shared_parameters']+report['private_parameters']
    reloaded=make_capacity_model(dataset,width);reloaded.load_state_dict(copy.deepcopy(model.state_dict()))
    for name,value in model.state_dict().items():
        assert torch.equal(value,reloaded.state_dict()[name])


@pytest.mark.parametrize('width',[.5,1.,2.])
def test_capacity_forward_routes_and_all_heads(width):
    mm=make_capacity_model('multimnist',width)
    assert mm(torch.zeros(2,1,36,36))['logits_l'].shape==(2,10)
    cf=make_capacity_model('cifar20',width)
    x=torch.randn(20,3,32,32);tasks=torch.arange(20)
    logits=cf(x,tasks)
    features=cf.shared(x)
    expected=torch.cat([head(features[t:t+1]) for t,head in enumerate(cf.heads)])
    torch.testing.assert_close(logits,expected)
    with pytest.raises(ValueError):make_capacity_model('cifar20',.25)


def test_cagrad_multimnist_epoch_recovery(tmp_path):
    from libmoon.model.multimnist_training import MultiMNISTTrainer
    data=[dict(data=torch.full((1,36,36),float(i)),labels_l=torch.tensor(i%10),labels_r=torch.tensor((i+1)%10)) for i in range(4)]
    trainer=MultiMNISTTrainer('cagrad',13,batch_size=2)
    events=[]
    trainer.train_epoch(data,on_update=events.append);trainer.save_checkpoint(tmp_path/'epoch.pt')
    assert len(events)==2 and events[-1]['method_identity']=='cagrad_shared_task_scaled'
    first=trainer.train_epoch(data)
    expected=copy.deepcopy(trainer.model.state_dict())
    other=MultiMNISTTrainer('cagrad',13,batch_size=2);other.load_checkpoint(tmp_path/'epoch.pt')
    second=other.train_epoch(data)
    assert first['batch_order_sha256']==second['batch_order_sha256']
    assert other.core.updates==4
    for key,value in expected.items():assert torch.equal(value,other.model.state_dict()[key])
