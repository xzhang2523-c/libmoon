"""Public inference, training-boundary and acquisition validation contracts.

Generated inputs exercise software behavior; no named dataset is opened.
"""
import copy
import json

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from libmoon.model.cifar100 import CIFAR100MultiHead
from libmoon.model.cifar100_predictor import (
    CIFAR100Predictor, evaluate_cifar100, save_cifar100_bundle,
)
from libmoon.model.multimnist_training import MultiMNISTTrainer
from libmoon.model.multimnist_preference import MultiMNISTPreferenceTrainer
from libmoon.solver.mobo import qlogehvi_workflow as qlog


class RoutedLogits(nn.Module):
    n_tasks = 3

    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([[3., 1.], [0., 2.], [1., 4.],
                                                [2., 1.], [1., 0.], [0., 3.], [1., 2.]]))
        self.child = nn.Dropout()
        self.fail = False

    def forward(self, x, tasks):
        assert not torch.is_grad_enabled()
        assert all(not module.training for module in self.modules())
        out = self.logits[x.long()]
        return out * float('nan') if self.fail else out


class RoutedRows:
    def __init__(self, tasks=(0, 1, 2, 0, 1, 2, 0)):
        self.tasks = torch.tensor(tasks)
        self.labels = torch.tensor([0, 1, 0, 1, 0, 1, 0])[:len(tasks)]

    def __len__(self):
        return len(self.tasks)

    def batch(self, rows):
        return torch.as_tensor(rows), self.tasks[rows], self.labels[rows]


def test_cifar_evaluation_reduces_realized_logits_and_preserves_modes():
    model, data = RoutedLogits().train(), RoutedRows()
    model.child.eval()
    modes = [m.training for m in model.modules()]
    metrics, outputs = evaluate_cifar100(model, data, batch_size=3, return_outputs=True)
    np.testing.assert_array_equal(outputs, model.logits.detach().numpy())
    losses = F.cross_entropy(torch.from_numpy(outputs).double(), data.labels, reduction='none')
    expected_accuracy = []
    for task in range(3):
        mask = data.tasks == task
        correct = int((torch.from_numpy(outputs).argmax(1)[mask] == data.labels[mask]).sum())
        assert metrics['per_task_count'][task] == int(mask.sum())
        assert metrics['per_task_correct'][task] == correct
        assert metrics['per_task_CE'][task] == pytest.approx(float(losses[mask].mean()), abs=1e-14)
        expected_accuracy.append(correct / int(mask.sum()))
    assert metrics['count'] == 7
    assert metrics['macro_accuracy'] == pytest.approx(np.mean(expected_accuracy))
    assert metrics['min_task_accuracy'] == min(expected_accuracy)
    np.testing.assert_array_equal(metrics['accuracy_quantiles'], np.quantile(expected_accuracy, [0, .1, .25, .5, .75, .9, 1]))
    assert [m.training for m in model.modules()] == modes
    alternate = evaluate_cifar100(model, data, batch_size=4)
    assert alternate['per_task_correct'] == metrics['per_task_correct']
    np.testing.assert_allclose(alternate['per_task_CE'], metrics['per_task_CE'], rtol=0, atol=1e-14)


@pytest.mark.parametrize('failure', ['missing_task', 'empty', 'nonfinite'])
def test_cifar_evaluation_failure_restores_mixed_modes(failure):
    model = RoutedLogits().train()
    model.child.eval()
    modes = [m.training for m in model.modules()]
    data = RoutedRows((0, 0)) if failure == 'missing_task' else RoutedRows(()) if failure == 'empty' else RoutedRows()
    model.fail = failure == 'nonfinite'
    with pytest.raises(FloatingPointError if model.fail else ValueError):
        evaluate_cifar100(model, data, batch_size=2)
    assert [m.training for m in model.modules()] == modes


@pytest.mark.parametrize('batch_size', [True, 0, -1, 1.5])
def test_cifar_evaluation_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match='batch size'):
        evaluate_cifar100(RoutedLogits(), RoutedRows(), batch_size=batch_size)


def test_cifar_bundle_validation_and_corruption_are_explicit(tmp_path):
    model = CIFAR100MultiHead(architecture='cifar100_coarse20_gn16_32_64.v1')
    metadata = dict(task_classes=np.arange(100).reshape(20, 5).tolist(), mean=[0.] * 3, std=[1.] * 3)
    with pytest.raises(ValueError, match='twenty'):
        save_cifar100_bundle(nn.Linear(1, 1), tmp_path / 'wrong-model', data_metadata=metadata)
    invalid = dict(metadata, task_classes=[[0] * 5] * 20)
    with pytest.raises(ValueError, match='mapping'):
        save_cifar100_bundle(model, tmp_path / 'wrong-mapping', data_metadata=invalid)
    with pytest.raises(ValueError, match='Reserved'):
        save_cifar100_bundle(model, tmp_path / 'reserved', data_metadata=metadata, metadata={'schema': 'override'})
    path = save_cifar100_bundle(model, tmp_path / 'bundle', data_metadata=metadata)
    predictor = CIFAR100Predictor.load(path)
    images = torch.zeros(2, 3, 32, 32, dtype=torch.uint8)
    result = predictor.predict(images, 4, batch_size=1)
    assert result['task_ids'].tolist() == [4, 4]
    np.testing.assert_array_equal(result['fine_predictions'], 20 + result['local_predictions'])
    for tasks in ([4.0, 4.0], [True, False], [4], [-1, 4], [4, 20]):
        with pytest.raises(ValueError):
            predictor.predict(images, tasks)
    with pytest.raises(ValueError, match='batch size'):
        predictor.predict(images, 4, batch_size=True)
    with pytest.raises(ValueError):
        predictor.predict(images[:0], [])
    original = (path / 'metadata.json').read_text()
    details = json.loads(original)
    details['schema'] = 'unrecognized'
    (path / 'metadata.json').write_text(json.dumps(details))
    with pytest.raises(ValueError, match='Unsupported'):
        CIFAR100Predictor.load(path)
    (path / 'metadata.json').write_text(original)
    with (path / 'weights.pt').open('ab') as stream:
        stream.write(b'corruption')
    with pytest.raises(ValueError, match='Weights'):
        CIFAR100Predictor.load(path)


@pytest.mark.parametrize('options', [
    {'method': 'unknown'}, {'seed': True}, {'seed': -1}, {'seed': 2**32},
    {'batch_size': 0}, {'batch_size': True}, {'batch_size': 1.5},
    {'learning_rate': 0}, {'learning_rate': float('nan')},
    {'device': 'meta'}, {'model': nn.Linear(1, 1)},
])
def test_multimnist_constructor_rejects_invalid_contract(options):
    with pytest.raises(ValueError):
        MultiMNISTTrainer(**(dict(method='ls', seed=0) | options))


def test_multimnist_empty_callback_and_checkpoint_guards(tmp_path):
    trainer = MultiMNISTTrainer('ls', 0, batch_size=1)
    with pytest.raises(ValueError, match='empty'):
        trainer.train_epoch([])
    with pytest.raises(TypeError, match='callable'):
        trainer.train_epoch([{}], on_update=3)
    with pytest.raises(TypeError, match='JSON object'):
        trainer.save_checkpoint(tmp_path / 'not-object.pt', context=[])
    checkpoint = trainer.save_checkpoint(tmp_path / 'valid.pt')
    saved = torch.load(checkpoint, weights_only=True)
    for key, value, message in [('schema', 'wrong', 'schema'),
                                 ('completed_epochs', -1, 'counters'),
                                 ('global_updates', True, 'counters')]:
        invalid = copy.deepcopy(saved)
        invalid[key] = value
        path = tmp_path / (key + '.pt')
        torch.save(invalid, path)
        with pytest.raises(ValueError, match=message):
            trainer.load_checkpoint(path)
    assert trainer.completed_epochs == trainer.global_updates == 0


@pytest.mark.parametrize('images', [torch.zeros(1, 1, 35, 36), torch.full((1, 1, 36, 36), float('nan'))])
def test_multimnist_invalid_images_do_not_commit_epoch(images, tmp_path):
    trainer = MultiMNISTTrainer('ls', 0, batch_size=1)
    dataset = [dict(data=images[0], labels_l=torch.tensor(0), labels_r=torch.tensor(1))]
    original = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    with pytest.raises(ValueError, match='finite MultiMNIST'):
        trainer.train_epoch(dataset)
    assert trainer.global_updates == trainer.completed_epochs == 0
    for k, v in trainer.model.state_dict().items():
        torch.testing.assert_close(v, original[k], rtol=0, atol=0)
    with pytest.raises(RuntimeError, match='boundary'):
        trainer.save_checkpoint(tmp_path / 'partial.pt')


def qlog_config(options=None, design=((.2, .4), (.6, .8))):
    return qlog._config('fixed-input-validation', [[0., 0.], [1., 1.]], 2, [3., 3.],
                        0, 4, 2, design, None, None, options)


@pytest.mark.parametrize('options', [[], {'unknown': 1}, {'mc_samples': 0},
    {'num_restarts': True}, {'raw_samples': 1.5}, {'maxiter': -1},
    {'init_batch_limit': 0}, {'init_batch_limit': True}, {'device': 0},
    {'device': 'meta'}, {'device': 'cpu:0'}, {'raw_samples': 1, 'num_restarts': 2}])
def test_qlog_configuration_rejects_invalid_options_before_fit(options):
    with pytest.raises(ValueError):
        qlog_config(options)


def test_qlog_design_and_unavailable_cuda_are_explicit(monkeypatch):
    with pytest.raises(ValueError, match='matrix'):
        qlog_config(design=[.2, .4])
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, 'is_available', lambda: False)
        with pytest.raises(RuntimeError, match='unavailable'):
            qlog_config({'device': 'cuda'})
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, 'is_available', lambda: True)
        patch.setattr(torch.cuda, 'device_count', lambda: 1)
        with pytest.raises(ValueError, match='index'):
            qlog_config({'device': 'cuda:1'})
    assert qlog_config({'init_batch_limit': 2})['solver_options']['init_batch_limit'] == 2


@pytest.mark.parametrize('options', [
    {'method': 'unknown'}, {'weights': None}, {'ray': [.5, .5]},
    {'weights': [.2, .2]}, {'weights': [-.1, 1.1]},
    {'method': 'epo', 'weights': None, 'ray': [0., 1.]},
    {'method': 'pmgda', 'weights': None, 'ray': None},
    {'pmgda_sigma': .5}, {'step_policy': 'unknown'},
    {'step_policy': 'directional_backtracking'}, {'seed': True},
    {'batch_size': 0}, {'learning_rate': float('inf')}, {'device': 'meta'},
])
def test_preference_trainer_rejects_mixed_or_invalid_contract(options):
    config = dict(method='ls', seed=0, weights=[.4, .6])
    with pytest.raises(ValueError):
        MultiMNISTPreferenceTrainer(**(config | options))


def test_preference_checkpoint_rejects_runtime_context_counters_and_history(tmp_path):
    trainer = MultiMNISTPreferenceTrainer('ls', 0, weights=[.4, .6])
    checkpoint = trainer.save_checkpoint(tmp_path / 'valid.pt', context={'fixture': 'generated'})
    original = torch.load(checkpoint, weights_only=True)
    cases = [('runtime', {}, 'source/runtime'), ('completed_epochs', -1, 'counter'),
             ('global_updates', True, 'counter'), ('history', [{}], 'history/counter')]
    for key, value, message in cases:
        invalid = copy.deepcopy(original)
        invalid[key] = value
        path = tmp_path / (key + '.pt')
        torch.save(invalid, path)
        with pytest.raises(ValueError, match=message):
            trainer.load_checkpoint(path, expected_context={'fixture': 'generated'})
    with pytest.raises(ValueError, match='context'):
        trainer.load_checkpoint(checkpoint, expected_context={'fixture': 'different'})
    assert trainer.completed_epochs == trainer.global_updates == 0
