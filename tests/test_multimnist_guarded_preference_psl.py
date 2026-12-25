"""Same-batch correction, failure rollback and continuation for image PSL."""
import copy

import numpy as np
import pytest
import torch

from libmoon.solver.psl.multimnist_guarded_preference_workflow import MultiMNISTGuardedPreferencePSL
from tests.test_multimnist_psl_workflow import Dataset, equal


@pytest.mark.parametrize('method', ['epo', 'pmgda'])
def test_guarded_real_step_and_complete_state_resume(method, tmp_path):
    torch.set_num_threads(1)
    data = Dataset()
    trainer = MultiMNISTGuardedPreferencePSL(method, 0, batch_size=4, learning_rate=.001,
                                             ray_hidden_dim=8, target_hidden_dim=8)
    pref = torch.tensor([[.2, .8]])
    first = trainer.train_batch(data.x[:4], data.y[:4], conditions=pref)
    assert first['guard']['active']
    assert first['guard']['correction_after'] < first['guard']['correction_before']
    assert first['guard']['additional_objective_gradient_calls'] == 2
    assert first['guard']['additional_correction_gradient_calls'] == 1
    assert first['guard']['additional_classifier_sample_forwards'] >= 8
    assert trainer.guard_statistics['updates'] == 1
    path = tmp_path / (method + '.pt')
    trainer.save(path, context={'dataset':'fixture'})
    expected_result = trainer.train_batch(data.x[:4], data.y[:4], conditions=pref)
    expected_state = trainer.state_dict()
    restored = MultiMNISTGuardedPreferencePSL.load(path, expected_context={'dataset':'fixture'})
    assert restored.train_batch(data.x[:4], data.y[:4], conditions=pref) == expected_result
    assert equal(expected_state, restored.state_dict())
    predictor = MultiMNISTGuardedPreferencePSL.load(path, inference_only=True)
    assert predictor.logits(data.x[:1], [.5,.5])[0].shape == (1,10)
    with pytest.raises(RuntimeError):
        predictor.train_batch(data.x[:4], data.y[:4], conditions=pref)


def test_rejected_correction_restores_parameters_optimizer_and_counters(monkeypatch):
    import libmoon.solver.psl.multimnist_guarded_preference_workflow as guard
    torch.set_num_threads(1)
    data = Dataset()
    trainer = MultiMNISTGuardedPreferencePSL('pmgda', 1, batch_size=4,
                                             ray_hidden_dim=8, target_hidden_dim=8)
    trainer.train_batch(data.x[:4], data.y[:4], conditions=[[.2,.8]])
    parameters = [p.detach().clone() for p in trainer.model.parameters()]
    gradients = [None if p.grad is None else p.grad.detach().clone() for p in trainer.model.parameters()]
    optimizer = copy.deepcopy(trainer.optimizer.state_dict())
    sampler = copy.deepcopy(trainer.condition_random.get_state())
    monkeypatch.setattr(guard, 'MAX_BACKTRACKS', 1)
    monkeypatch.setattr(trainer, '_batch_losses',
                        lambda x,y,ray: torch.tensor([100.,1.],device=ray.device))
    with pytest.raises(FloatingPointError, match='rejected every|not a correction descent'):
        trainer.train_batch(data.x[:4], data.y[:4], conditions=[[.2,.8]])
    assert trainer.failed and (trainer.completed_updates, trainer.sample_visits) == (1,4)
    assert all(torch.equal(p, before) and ((p.grad is None and grad is None)
               or (p.grad is not None and grad is not None and torch.equal(p.grad,grad)))
               for p, before, grad in zip(trainer.model.parameters(), parameters, gradients))
    assert equal(trainer.optimizer.state_dict(), optimizer)
    after = trainer.condition_random.get_state()
    assert after[0] == sampler[0] and np.array_equal(after[1], sampler[1]) and after[2:] == sampler[2:]
    assert trainer.guard_statistics['updates'] == 1
    with pytest.raises(RuntimeError):
        trainer.state_dict()


def test_guard_rejects_multiple_conditions_without_training():
    with pytest.raises(ValueError, match='one condition'):
        MultiMNISTGuardedPreferencePSL('pmgda', 0, conditions_per_update=2)


@pytest.mark.parametrize('method', ['epo', 'pmgda'])
def test_guard_recovers_from_uphill_optimizer_proposal(method, monkeypatch):
    torch.set_num_threads(1)
    data = Dataset()
    trainer = MultiMNISTGuardedPreferencePSL(method, 0, batch_size=4, learning_rate=.001,
                                             ray_hidden_dim=8, target_hidden_dim=8)

    def uphill_step():
        with torch.no_grad():
            for p in trainer.model.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=trainer.config['learning_rate'])

    monkeypatch.setattr(trainer.optimizer, 'step', uphill_step)
    result = trainer.train_batch(data.x[:4], data.y[:4], conditions=[[.2, .8]])
    assert result['guard']['active'] and result['guard']['fallback'] == 'core_weighted_gradient'
    assert result['guard']['correction_after'] < result['guard']['correction_before']
    assert trainer.guard_statistics['fallback_updates'] == 1


def test_sampled_condition_and_batch_cursor_resume(tmp_path):
    data = Dataset()
    trainer = MultiMNISTGuardedPreferencePSL('pmgda', 2, batch_size=4,
                                             ray_hidden_dim=8, target_hidden_dim=8)
    trainer.train_dataset_step(data)
    path = tmp_path/'partial.pt'
    trainer.save(path)
    expected = trainer.train_dataset_step(data)
    state = trainer.state_dict()
    restored = MultiMNISTGuardedPreferencePSL.load(path)
    assert restored.train_dataset_step(data) == expected
    assert equal(state, restored.state_dict())
    damaged = torch.load(path, map_location='cpu', weights_only=True)
    damaged['guard_adapter']['source'] = 'wrong'
    torch.save(damaged, tmp_path/'wrong.pt')
    with pytest.raises(ValueError, match='execution source changed'):
        MultiMNISTGuardedPreferencePSL.load(tmp_path/'wrong.pt')
