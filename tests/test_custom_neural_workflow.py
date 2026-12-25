"""Public-core use with an external model; no image trainer or data registry."""
import copy
import importlib.util
from pathlib import Path

import pytest
import torch


def example():
    path = Path(__file__).resolve().parents[1]/'examples/custom_neural_workflow.py'
    spec = importlib.util.spec_from_file_location('user_neural_example', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def same(a, b):
    if isinstance(a, torch.Tensor): return torch.equal(a, b)
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize('method', ['mgda', 'famo'])
def test_custom_model_full_epoch_recovery_and_input_binding(method):
    e = example(); data = e.demo_data()
    before = torch.get_rng_state().clone()
    original = e.UserLoop(method); original.train_epoch(data)
    saved = original.state_dict(); copy_saved = copy.deepcopy(saved)
    restored = e.UserLoop(method); restored.load_state_dict(saved)
    original.train_epoch(data); restored.train_epoch(data)
    assert same(original.state_dict(), restored.state_dict())
    assert same(saved, copy_saved)
    assert original.updates == 10 and original.sample_visits == 202
    assert original.jacobian_calls == (0 if method == 'famo' else 10)
    assert torch.equal(before, torch.get_rng_state())
    data['train_y'] = data['train_y'].clone(); data['train_y'][0, 0] += 1
    with pytest.raises(ValueError, match='data changed'): restored.train_epoch(data)


@pytest.mark.parametrize('method', ['mgda', 'famo'])
def test_same_instance_recovers_complete_state_after_partial_epoch_failure(method, monkeypatch):
    e = example(); data = e.demo_data()
    interrupted = e.UserLoop(method); interrupted.train_epoch(data)
    saved = interrupted.state_dict(); untouched = copy.deepcopy(saved)
    control = e.UserLoop(method); control.load_state_dict(saved)

    # Fail after a real model/Adam step and before the epoch is committed.
    # FAMO also has a pending loss update at this point.
    original_step = interrupted.optimizer.step
    def interrupted_step(*args, **kwargs):
        original_step(*args, **kwargs)
        raise RuntimeError('simulated interruption')
    with monkeypatch.context() as patch:
        patch.setattr(interrupted.optimizer, 'step', interrupted_step)
        with pytest.raises(RuntimeError, match='simulated interruption'):
            interrupted.train_epoch(data)

    with pytest.raises(RuntimeError, match='completed'):
        interrupted.state_dict()
    with pytest.raises(RuntimeError, match='Restore a complete epoch'):
        interrupted.train_epoch(data)
    incompatible = copy.deepcopy(saved); incompatible['runtime']['torch'] = 'other runtime'
    with pytest.raises(ValueError, match='numerical stack'):
        interrupted.load_state_dict(incompatible)

    interrupted.load_state_dict(saved)
    assert same(interrupted.state_dict(), saved)
    assert same(saved, untouched)
    interrupted.train_epoch(data); control.train_epoch(data)
    assert same(interrupted.state_dict(), control.state_dict())


def test_famo_matches_loss_derivative_and_never_requests_model_jacobian(monkeypatch):
    e = example(); user = e.UserLoop('famo'); data = e.demo_data()
    reference = copy.deepcopy(user.model)
    optimizer = torch.optim.Adam(reference.parameters(), lr=.002)
    x, y = data['train_x'][:24], data['train_y'][:24]
    losses = e.task_losses(reference, x, y)
    weights = torch.full((3,), 1/3)
    distance = losses.detach()+1e-8
    coefficients = weights/distance/(weights/distance).sum()
    (coefficients*losses).sum().backward()
    torch.nn.utils.clip_grad_norm_(reference.shared.parameters(), 1.)
    optimizer.step()
    monkeypatch.setattr(e, 'shared_jacobian', lambda *a: pytest.fail('FAMO requested full task Jacobian'))
    user.step(x, y)
    for a, b in zip(user.model.parameters(), reference.parameters()):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)
    assert user.core.updates == 1 and user.jacobian_calls == 0
    with pytest.raises(RuntimeError, match='completed'): user.state_dict()


def test_mgda_private_heads_use_same_task_coefficients():
    e = example(); user = e.UserLoop('mgda'); data = e.demo_data()
    reference = copy.deepcopy(user.model); x, y = data['train_x'][:24], data['train_y'][:24]
    losses = e.task_losses(reference, x, y)
    j = e.shared_jacobian(losses, list(reference.shared.parameters()))
    alpha = user.core.get_alpha(j, losses.detach(), 0).detach()
    # Three-dimensional simplex reference independently enumerates active faces.
    import itertools
    import numpy as np
    gram = j.double().numpy() @ j.double().numpy().T
    candidates = []
    for size in range(1, 4):
        for ids in itertools.combinations(range(3), size):
            block = gram[np.ix_(ids, ids)]
            mat = np.block([[block, np.ones((size, 1))], [np.ones((1, size)), np.zeros((1, 1))]])
            sol = np.linalg.lstsq(mat, np.r_[np.zeros(size), 1.], rcond=None)[0][:size]
            if min(sol) >= -1e-10:
                value = np.zeros(3); value[list(ids)] = sol; candidates.append((value @ gram @ value, value))
    best = min(candidates, key=lambda p: p[0])[1]
    np.testing.assert_allclose(alpha.double().numpy() @ j.double().numpy(), best @ j.double().numpy(), atol=2e-5, rtol=2e-5)
    optimizer = torch.optim.Adam(reference.parameters(), lr=.002)
    (alpha*losses).sum().backward(); optimizer.step()
    user.step(x, y)
    assert same(user.model.state_dict(), reference.state_dict())
