"""Real image networks and optimizers on small, generated data; no downloads."""
import numpy as np
import pytest
import torch
from torch.utils.data import Dataset, DataLoader
from libmoon.solver.gradient.methods.core import core_mtl
from libmoon.model.lenet import MultiLeNet
from libmoon.problem.mtl.objectives import CrossEntropyLoss
from libmoon.util.gradient import calc_gradients_mtl
from libmoon.solver.gradient.methods.core.core_solver import MGDAUBCore
from libmoon.solver.gradient.methods.base_solver import AggCore


class Images(Dataset):
    def __init__(self, size, seed):
        generator = torch.Generator().manual_seed(seed)
        self.x = torch.rand(size, 1, 36, 36, generator=generator)
        self.y = torch.randint(0, 10, (size, 2), generator=generator)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return dict(data=self.x[index], labels_l=self.y[index, 0], labels_r=self.y[index, 1])

    def task_names(self):
        return ['l', 'r']


@pytest.fixture
def datasets(monkeypatch):
    splits = {'train': Images(2, 21), 'test': Images(3, 85)}
    monkeypatch.setattr(core_mtl, 'get_dataset', lambda name, type='train': splits[type])
    return splits


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    torch.manual_seed(42)
    np.random.seed(42)
    return request.param


def test_image_model_and_task_gradient_routing(device):
    model = MultiLeNet((1, 36, 36)).to(device)
    batch = next(iter(DataLoader(Images(2, 21), batch_size=2)))
    batch = {key: value.to(device) for key, value in batch.items()}
    tensor_output, dict_output = model(batch['data']), model(batch)
    for key in tensor_output:
        torch.testing.assert_close(tensor_output[key], dict_output[key])
    objectives = [CrossEntropyLoss('labels_r', 'logits_r'), CrossEntropyLoss('labels_l', 'logits_l')]
    actual = calc_gradients_mtl(batch['data'], batch, model, objectives)
    shared = [(name, p) for name, p in model.named_parameters() if name.startswith('shared.')]
    for obj, row in zip(objectives, actual):
        expected = torch.autograd.grad(obj(dict_output[obj.logits_name], **batch),
                                       [p for _, p in shared], retain_graph=True)
        assert list(row) == [name for name, _ in shared]
        for value, reference in zip(row.values(), expected):
            torch.testing.assert_close(value, reference)


@pytest.mark.parametrize('method', ['agg', 'mgda'])
def test_discrete_image_solver_updates_shared_and_both_heads(datasets, device, method):
    prefs = torch.tensor([[0.4, 0.6]])
    core = AggCore(prefs) if method == 'agg' else MGDAUBCore()
    solver = core_mtl.GradBaseMTLSolver('mnist', 2, 1e-3, 1, core, prefs, device=device)
    model = solver.model_arr[0]
    assert next(model.parameters()).device.type == device
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    result = solver.solve()
    assert np.isfinite(result['loss']).all()
    for prefix in ['shared.', 'private_left.', 'private_right.']:
        assert any(not torch.equal(before[name], p) for name, p in model.named_parameters()
                   if name.startswith(prefix))


@pytest.mark.parametrize('method', ['agg_ls', 'epo', 'pmgda'])
def test_hypernetwork_real_training_step(datasets, device, method):
    solver = core_mtl.GradBasePSLMTLSolver('mnist', 2, 1e-4, 1, device, method)
    before = {name: p.detach().clone() for name, p in solver.hnet.named_parameters()}
    result = solver.solve()
    assert np.isfinite(result['train_loss']).all()
    prefixes = ['ray_mlp.', 'task_0_', 'task_1_'] if method == 'agg_ls' else ['ray_mlp.', 'task_']
    for prefix in prefixes:
        assert any(not torch.equal(before[name], p) for name, p in solver.hnet.named_parameters()
                   if name.startswith(prefix))
    evaluation = solver.eval(2)
    assert evaluation['eval_loss'].shape == (2, 2)
    assert np.isfinite(evaluation['eval_loss']).all()


def test_eval_uses_test_samples_weighted_mean_and_restores_mode(datasets, device):
    solver = core_mtl.GradBasePSLMTLSolver('mnist', 2, 1e-4, 1, device, 'agg_ls')
    solver.test_loader = DataLoader(datasets['test'], batch_size=2)
    observations = []
    hook = solver.hnet.register_forward_pre_hook(
        lambda model, args: observations.append((model.training, torch.is_grad_enabled())))
    solver.hnet.train()
    solver.net.eval()
    result = solver.eval(2)
    hook.remove()
    assert observations and all(state == (False, False) for state in observations)
    assert solver.hnet.training and not solver.net.training
    batch = next(iter(DataLoader(datasets['test'], batch_size=3)))
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.no_grad():
        expected = []
        for pref in result['prefs']:
            weights = solver.hnet(torch.as_tensor(pref, device=device))
            logits = solver.net(batch['data'], weights)
            expected.append([obj(output, **batch).item() for obj, output in zip(solver.obj_arr, logits)])
    np.testing.assert_allclose(result['eval_loss'], expected, rtol=2e-5, atol=2e-5)
    # Changing train data cannot change a test-set evaluation.
    datasets['train'].x.fill_(99)
    np.testing.assert_allclose(solver.eval(2)['eval_loss'], result['eval_loss'], rtol=1e-6)


def test_eval_rejects_empty_test_set_and_restores_modes(datasets, device):
    solver = core_mtl.GradBasePSLMTLSolver('mnist', 2, 1e-4, 1, device, 'agg_ls')
    solver.test_loader = DataLoader(Images(0, 55), batch_size=2)
    solver.hnet.eval()
    solver.net.train()
    with pytest.raises(ValueError, match='empty test loader'):
        solver.eval(2)
    assert not solver.hnet.training and solver.net.training
    with pytest.raises(ValueError, match='positive integer'):
        solver.eval(0)
