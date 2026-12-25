"""FAMO loss gradients, state boundaries, routing and two-forward contract."""
import copy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import libmoon.model.multimnist_training as training
from libmoon.model.multimnist_training import MultiMNISTTrainer
from libmoon.solver.gradient.methods.core.famo_core import FAMOCore


def same(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def test_log_loss_gradient_uses_detached_normalizer():
    core = FAMOCore()
    losses = torch.tensor([2., 4.], requires_grad=True)
    objective = core.get_weighted_loss(losses)
    objective.backward()
    torch.testing.assert_close(losses.grad, torch.tensor([2/3, 1/3]))
    assert sum(core.last_diagnostics['effective_loss_weights_before']) == pytest.approx(1.)
    core.update(torch.tensor([1.8, 3.9]))
    assert core.updates == 1 and not torch.equal(core.w.detach(), torch.zeros(2))


def test_warm_weight_adam_and_lower_bounds_restore_exactly():
    original = FAMOCore()
    original.set_min_losses(torch.tensor([.1, .2]))
    original.get_weighted_loss(torch.tensor([2., 4.], requires_grad=True)).backward()
    original.update(torch.tensor([1.9, 3.8]))
    state = original.state_dict()
    saved_snapshot = copy.deepcopy(state)
    restored = FAMOCore()
    restored.load_state_dict(state)
    for core in [original, restored]:
        core.get_weighted_loss(torch.tensor([1.8, 3.6], requires_grad=True)).backward()
        core.update(torch.tensor([1.6, 3.5]))
    assert same(original.state_dict(), restored.state_dict())
    assert same(state, saved_snapshot), 'Advancing live optimizers must not mutate the saved snapshot'


def test_pending_update_cannot_be_saved_or_reordered():
    core = FAMOCore()
    with pytest.raises(RuntimeError, match='preceding'):
        core.update(torch.ones(2))
    core.get_weighted_loss(torch.ones(2, requires_grad=True))
    with pytest.raises(RuntimeError, match='completed'):
        core.state_dict()
    with pytest.raises(RuntimeError, match='post-model'):
        core.get_weighted_loss(torch.ones(2, requires_grad=True))
    core.update(torch.tensor([.9, .8]))
    assert core.state_dict()['updates'] == 1
    with pytest.raises(ValueError, match='lower bounds'):
        core.get_weighted_loss(torch.tensor([-1., 2.]))


def test_trainer_skips_jacobian_and_clips_only_shared_parameters(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(31)
        x = torch.tensor(rng.integers(0, 256, (2, 1, 36, 36)), dtype=torch.float32)
        y = torch.tensor([[1, 4], [2, 7]])
        dataset = [dict(data=x[i], labels_l=y[i, 0], labels_r=y[i, 1]) for i in range(2)]
        trainer = MultiMNISTTrainer('famo', 4, batch_size=2)
        reference = copy.deepcopy(trainer.model)
        generator = torch.Generator().set_state(trainer.generator.get_state())
        order = torch.randperm(2, generator=generator)
        outputs = reference(x[order])
        losses = torch.stack([F.cross_entropy(outputs[f'logits_{t}'], y[order, i])
                              for i, t in enumerate(('l', 'r'))])
        # Independent effective model-gradient coefficients, no log objective.
        coefficients = 1 / (losses.detach()+1e-8)
        coefficients /= coefficients.sum()
        (coefficients*losses).sum().backward()
        norm = torch.nn.utils.clip_grad_norm_(list(reference.shared.parameters()), 1.)
        assert norm > 1, 'This case must exercise clipping'
        expected = {name: p.grad.detach().clone() for name, p in reference.named_parameters()}
        def forbidden(*args, **kwargs):
            raise AssertionError('FAMO must not construct a task Jacobian')
        monkeypatch.setattr(training, 'calc_gradients_mtl', forbidden)
        calls = []
        trainer.model.register_forward_pre_hook(lambda model, args: calls.append(
            (torch.is_grad_enabled(), model.training, args[0].detach().clone())))
        captured = {}
        step = trainer.optimizer.step
        def capture():
            captured.update({name: p.grad.detach().clone() for name, p in trainer.model.named_parameters()})
            return step()
        trainer.optimizer.step = capture
        events = []
        trainer.train_epoch(dataset, on_update=events.append)
        assert len(calls) == 2
        assert calls[0][:2] == (True, True) and calls[1][:2] == (False, True)
        assert torch.equal(calls[0][2], calls[1][2])
        for name in captured:
            torch.testing.assert_close(captured[name], expected[name], rtol=1e-5, atol=1e-6)
        assert trainer.core.updates == trainer.global_updates == 1
        assert events[0]['task_weight_updates'] == 1 and 'alpha' not in events[0]
    finally:
        torch.set_num_threads(previous)
