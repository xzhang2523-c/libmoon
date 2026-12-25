"""PCGrad geometry, head routing and independent projection RNG contracts."""
import copy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from libmoon.model.multimnist_training import MultiMNISTTrainer
from libmoon.solver.gradient.methods.core.pcgrad_core import (
    PCGradCore, project_conflicting_gradients,
)


def numpy_direction(jacobian, orders):
    original = np.array(jacobian, dtype=np.float64, copy=True)
    result = original.copy()
    for i, order in enumerate(orders):
        for j in order:
            norm = np.dot(original[j], original[j])
            inner = np.dot(result[i], original[j])
            if norm > 0 and inner < 0:
                result[i] = result[i] - inner / norm * original[j]
    return result.sum(axis=0)


@pytest.mark.parametrize('values,expected', [
    ([[1., 0.], [0., 2.]], [1., 2.]),
    ([[1., 0.], [-1., 1.]], [.5, 1.5]),
    ([[1., 0.], [-1., 0.]], [0., 0.]),
    ([[1., 2.], [1., 2.]], [2., 4.]),
    ([[0., 0.], [1., 2.]], [1., 2.]),
    ([[0., 0.], [0., 0.]], [0., 0.]),
])
def test_two_task_hand_computed_sum(values, expected):
    jacobian = torch.tensor(values)
    saved = jacobian.clone()
    direction, rows, _ = project_conflicting_gradients(jacobian, [[1], [0]])
    torch.testing.assert_close(direction, torch.tensor(expected), rtol=0, atol=0)
    assert direction.dtype == jacobian.dtype and not direction.requires_grad
    assert torch.equal(jacobian, saved)
    assert torch.isfinite(rows).all()


def test_three_task_order_and_original_targets_match_independent_reference():
    jacobian = torch.tensor([[1., 0.], [-1., 1.], [-1., -1.]], dtype=torch.float64)
    orders = [[1, 2], [2, 0], [0, 1]]
    reverse = [row[::-1] for row in orders]
    core = PCGradCore(7)
    first = core.get_gradient(jacobian, orders=orders)
    second = core.get_gradient(jacobian, orders=reverse)
    np.testing.assert_allclose(first.numpy(), numpy_direction(jacobian, orders), rtol=0, atol=1e-14)
    np.testing.assert_allclose(second.numpy(), numpy_direction(jacobian, reverse), rtol=0, atol=1e-14)
    assert not torch.equal(first, second), 'This case must detect an ignored task order'


def test_projection_rng_roundtrip_is_independent_from_global_rng():
    jacobian = torch.tensor([[1., 0.], [-1., 1.], [-1., -1.]])
    original = PCGradCore(17)
    original.get_gradient(jacobian)
    state = original.state_dict()
    expected = [(original.get_gradient(jacobian), copy.deepcopy(original.last_diagnostics)) for _ in range(4)]
    restored = PCGradCore(99)
    torch.manual_seed(73)
    restored.load_state_dict(state)
    for direction, details in expected:
        torch.testing.assert_close(restored.get_gradient(jacobian), direction, rtol=0, atol=0)
        assert restored.last_diagnostics == details


def test_trainer_projects_only_shared_gradient_and_preserves_private_tasks():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(31)
        x = torch.tensor(rng.integers(0, 256, (2, 1, 36, 36)), dtype=torch.float32)
        y = torch.tensor([[1, 4], [2, 7]])
        dataset = [dict(data=x[i], labels_l=y[i, 0], labels_r=y[i, 1]) for i in range(2)]
        trainer = MultiMNISTTrainer('pcgrad', 4, batch_size=2)
        generator = torch.Generator().set_state(trainer.generator.get_state())
        order = torch.randperm(2, generator=generator)
        output = trainer.model(x[order])
        losses = [F.cross_entropy(output[f'logits_{t}'], y[order, i]) for i, t in enumerate(('l', 'r'))]
        named = list(trainer.model.named_parameters())
        full = []
        for loss in losses:
            values = torch.autograd.grad(loss, [p for _, p in named], retain_graph=True, allow_unused=True)
            full.append([torch.zeros_like(p) if g is None else g for (_, p), g in zip(named, values)])
        shared = [i for i, (name, _) in enumerate(named) if name.startswith('shared.')]
        jacobian = np.stack([torch.cat([task[i].reshape(-1) for i in shared]).numpy() for task in full])
        expected_shared = numpy_direction(jacobian, [[1], [0]])
        expected = [full[0][i] + full[1][i] for i in range(len(named))]
        offset = 0
        for i in shared:
            size = named[i][1].numel()
            expected[i] = torch.tensor(expected_shared[offset:offset+size], dtype=torch.float32).reshape_as(named[i][1])
            offset += size
        captured = {}
        step = trainer.optimizer.step
        def capture():
            captured.update({name: p.grad.clone() for name, p in named})
            return step()
        trainer.optimizer.step = capture
        events = []
        trainer.train_epoch(dataset, on_update=events.append)
        for i, (name, _) in enumerate(named):
            torch.testing.assert_close(captured[name], expected[i], rtol=1e-5, atol=1e-6)
        assert 'alpha' not in events[0]
        assert events[0]['projection_orders'] == [[1], [0]]
        assert events[0]['method_identity'] == 'pcgrad_shared_sum'
    finally:
        torch.set_num_threads(previous)


def test_invalid_order_or_nonfinite_input_is_rejected():
    with pytest.raises(ValueError, match='every other task'):
        project_conflicting_gradients(torch.ones(2, 3), [[0], [1]])
    with pytest.raises(ValueError, match='finite'):
        project_conflicting_gradients(torch.tensor([[float('nan')], [1.]]), [[1], [0]])
