"""Analytical checks of task Jacobians and the actual optimizer update."""
import numpy as np
import pytest
import torch
from torch import nn

from libmoon.util.gradient import calc_gradients_mtl, flatten_grads
from libmoon.solver.gradient.methods.core.core_mtl import GradBaseMTLSolver


class TinyModel(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(2., dtype=torch.float64, device=device))
        self.b = nn.Parameter(torch.tensor(3., dtype=torch.float64, device=device))
        self.unused = nn.Parameter(torch.tensor(7., dtype=torch.float64, device=device))
        self.frozen = nn.Parameter(torch.tensor(11., dtype=torch.float64, device=device), requires_grad=False)
        self.calls = 0

    def forward(self, data):
        self.calls += 1
        # Deterministic changing state exposes extra forward calls without
        # depending on a particular random Dropout mask.
        scale = data.mean() * self.calls
        return {'logits': (self.a * scale, self.b * scale)}


def left(logits, **batch):
    return logits[0].square()


def right(logits, **batch):
    return logits[1].square()


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return request.param


def test_helper_keeps_parameter_coordinates_and_existing_gradients(device):
    model = TinyModel(device)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.full_like(parameter, 9.)
    gradients = calc_gradients_mtl(torch.ones(2, device=device), {}, model, [left, right])
    assert model.calls == 1
    assert [list(row) for row in gradients] == [['a', 'b', 'unused']] * 2
    actual = torch.stack([flatten_grads(row) for row in gradients])
    torch.testing.assert_close(actual, torch.tensor([[4., 0., 0.], [0., 6., 0.]],
                                                   device=device, dtype=torch.float64))
    for parameter in model.parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 9.))


def test_private_parameters_are_excluded_without_changing_other_columns(device):
    model = TinyModel(device)
    model.private_params = lambda: ['b']
    gradients = calc_gradients_mtl(torch.ones(2, device=device), {}, model, [left, right])
    assert [list(row) for row in gradients] == [['a', 'unused']] * 2
    actual = torch.stack([flatten_grads(row) for row in gradients])
    torch.testing.assert_close(actual, torch.tensor([[4., 0.], [0., 0.]], device=device,
                                                   dtype=torch.float64))


class RecordingCore:
    core_name = 'MGDAUBCore'

    def __init__(self):
        # CPU output deliberately checks the solver's device conversion.
        self.alpha = torch.tensor([0.25, 0.75], requires_grad=True)

    def get_alpha(self, jacobian, losses, idx):
        self.jacobian = jacobian.detach().clone()
        self.losses = losses.detach().clone()
        return self.alpha


def make_solver(model, core):
    solver = GradBaseMTLSolver.__new__(GradBaseMTLSolver)
    solver.epoch = 1
    solver.n_prob = 1
    solver.prefs = torch.tensor([[0.25, 0.75]])
    solver.model_arr = [model]
    solver.optimizer_arr = [torch.optim.SGD(model.parameters(), lr=0.1)]
    solver.train_loader = [{'data': torch.ones(2)}]
    solver.obj_arr = [left, right]
    solver.core_solver = core
    solver.is_agg = False
    return solver


def test_solver_combines_jacobian_from_same_forward_and_applies_exact_update(device):
    model, core = TinyModel(device), RecordingCore()
    result = make_solver(model, core).solve()
    assert model.calls == 1
    torch.testing.assert_close(core.jacobian, torch.tensor([[4., 0., 0.], [0., 6., 0.]],
                                                          device=device, dtype=torch.float64))
    np.testing.assert_allclose(result['loss'], [[4., 9.]])
    assert model.a.item() == pytest.approx(1.9)
    assert model.b.item() == pytest.approx(2.55)
    assert model.unused.item() == 7.
    assert model.frozen.grad is None
    assert core.alpha.grad is None


class TransportCore:
    core_name = 'MOOSVGDCore'

    def get_gradient(self, jacobian, positions, losses):
        assert positions.shape == (1, 3)
        expected = jacobian.new_tensor([[[4., 0., 0.], [0., 6., 0.]]])
        torch.testing.assert_close(jacobian, expected)
        return jacobian[:, 0] * 0.25 + jacobian[:, 1] * 0.75


def test_transport_uses_all_trainable_parameters_including_private_heads(device):
    model = TinyModel(device)
    model.private_params = lambda: ['b']
    make_solver(model, TransportCore()).solve()
    assert model.a.item() == pytest.approx(1.9)
    assert model.b.item() == pytest.approx(2.55)
    assert model.frozen.grad is None


@pytest.mark.parametrize('method', ['mgda', 'agg', 'hv', 'moosvgd'])
def test_real_core_matches_analytical_parameter_step(device, method):
    from libmoon.solver.gradient.methods.core.core_solver import MGDAUBCore
    from libmoon.solver.gradient.methods.base_solver import AggCore
    from libmoon.solver.gradient.methods.gradhv_solver import GradHVCore
    from libmoon.solver.gradient.methods.moosvgd_solver import MOOSVGDCore

    prefs = torch.tensor([[0.25, 0.75]])
    if method == 'mgda':
        core, alpha = MGDAUBCore(), [36 / 52, 16 / 52]
    elif method == 'moosvgd':
        # Singleton has no kernel repulsion: exact MGDA direction.
        core, alpha = MOOSVGDCore(3, prefs), [36 / 52, 16 / 52]
    elif method == 'agg':
        core, alpha = AggCore(prefs), [0.25, 0.75]
    else:
        core = GradHVCore(2, 3, 'custom', ref_point=[10., 10.])
        alpha = [1 / np.sqrt(37), 6 / np.sqrt(37)]
    model = TinyModel(device)
    solver = make_solver(model, core)
    if method == 'agg':
        solver.is_agg, solver.agg_name = True, 'ls'
    result = solver.solve()
    assert model.calls == 1
    np.testing.assert_allclose(result['loss'], [[4., 9.]])
    np.testing.assert_allclose([model.a.item(), model.b.item()],
                               [2 - 0.1 * 4 * alpha[0], 3 - 0.1 * 6 * alpha[1]], rtol=1e-7)
    assert model.unused.item() == 7.
    assert model.frozen.grad is None


def test_cached_losses_and_constant_task_do_not_rerun_or_consume_graph(device):
    model = TinyModel(device)
    logits = model(torch.ones(2, device=device))['logits']
    loss = left(logits)
    gradients = calc_gradients_mtl(None, {}, model, [],
                                   losses=[loss, loss.new_tensor(5.)])
    assert model.calls == 1
    torch.testing.assert_close(flatten_grads(gradients[1]),
                               torch.zeros(3, device=device, dtype=torch.float64))
    loss.backward()
    assert model.a.grad.item() == 4.
    assert model.b.grad is None
