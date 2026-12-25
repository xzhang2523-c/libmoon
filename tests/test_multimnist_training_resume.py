"""CPU checks for exact epoch continuation, distinct from inference reload."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

from libmoon.model.multimnist_training import MultiMNISTTrainer


class ArrayDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels):
        self.images = torch.as_tensor(images).float()
        self.labels = torch.as_tensor(labels).long()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return dict(data=self.images[index], labels_l=self.labels[index, 0],
                    labels_r=self.labels[index, 1])


@pytest.fixture
def dataset():
    generator = np.random.default_rng(27)
    return ArrayDataset(generator.integers(0, 256, (5, 1, 36, 36), dtype=np.uint8),
                        generator.integers(0, 10, (5, 2), dtype=np.int64))


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def assert_nested_equal(first, second):
    if isinstance(first, torch.Tensor):
        assert isinstance(second, torch.Tensor)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    elif isinstance(first, dict):
        assert isinstance(second, dict)
        assert first.keys() == second.keys()
        for key in first:
            assert_nested_equal(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert type(first) is type(second)
        assert len(first) == len(second)
        for left, right in zip(first, second):
            assert_nested_equal(left, right)
    else:
        assert first == second


@pytest.mark.parametrize('method', ['ls', 'shared_parameter_mgda_legacy', 'pcgrad', 'famo'])
def test_epoch_resume_exactly_matches_continuous_training(dataset, tmp_path, method):
    context = {'protocol': 'unit-boundary', 'data': 'five-fixed-generated-rows'}
    continuous = MultiMNISTTrainer(method, 14, batch_size=2)
    reference_first = continuous.train_epoch(dataset)
    reference_second = continuous.train_epoch(dataset)
    reference_state = {name: value.clone() for name, value in continuous.model.state_dict().items()}
    reference_adam = continuous.optimizer.state_dict()
    expected_rng = (random.random(), np.random.rand(), torch.rand(3))
    split = MultiMNISTTrainer(method, 14, batch_size=2)
    actual_first = split.train_epoch(dataset)
    checkpoint = split.save_checkpoint(tmp_path / 'epoch-001.pt', context=context)
    resumed = MultiMNISTTrainer(method, 14, batch_size=2)
    # Loading must override constructor initialization and intervening randomness.
    random.random()
    np.random.rand(19)
    torch.rand(33)
    restored = resumed.load_checkpoint(checkpoint, expected_context=context)
    assert restored['completed_epochs'] == 1 and restored['global_updates'] == 3
    events = []
    actual_second = resumed.train_epoch(dataset, on_update=events.append)
    assert actual_first == reference_first
    assert actual_second == reference_second
    assert actual_second['sample_count'] == 5 and actual_second['updates'] == 3
    assert actual_second['completed_epochs'] == 2 and actual_second['global_updates'] == 6
    assert [event['sample_count'] for event in events] == [2, 2, 1]
    assert [event['global_update'] for event in events] == [4, 5, 6]
    assert all(event['device'] == 'cpu' and event['epoch'] == 2 for event in events)
    assert_nested_equal(reference_state, resumed.model.state_dict())
    assert_nested_equal(reference_adam, resumed.optimizer.state_dict())
    assert_nested_equal(expected_rng, (random.random(), np.random.rand(), torch.rand(3)))
    assert_nested_equal(continuous.generator.get_state(), resumed.generator.get_state())


@pytest.mark.parametrize('method', ['ls', 'shared_parameter_mgda_legacy', 'pcgrad', 'famo'])
def test_resume_in_fresh_cpu_process(dataset, tmp_path, method):
    context = {'protocol': 'fresh-process-v1'}
    data_file = tmp_path / 'rows.npz'
    np.savez(data_file, images=dataset.images.numpy(), labels=dataset.labels.numpy())
    trainer = MultiMNISTTrainer(method, 9, batch_size=2)
    trainer.train_epoch(dataset)
    checkpoint = trainer.save_checkpoint(tmp_path / 'epoch-001.pt', context=context)
    expected_epoch = trainer.train_epoch(dataset)
    expected = trainer.save_checkpoint(tmp_path / 'expected-epoch-002.pt', context=context)
    output = tmp_path / 'fresh-epoch-002.pt'
    summary_file = tmp_path / 'fresh-summary.json'
    script = '''
import json, random, sys
import numpy as np
import torch
from libmoon.model.multimnist_training import MultiMNISTTrainer
torch.set_num_threads(1)
class Rows(torch.utils.data.Dataset):
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as values:
            self.x = torch.from_numpy(values['images']).float()
            self.y = torch.from_numpy(values['labels']).long()
    def __len__(self): return len(self.x)
    def __getitem__(self, index):
        return dict(data=self.x[index], labels_l=self.y[index,0], labels_r=self.y[index,1])
trainer = MultiMNISTTrainer(sys.argv[1], 9, batch_size=2)
random.random(); np.random.rand(11); torch.rand(19)
trainer.load_checkpoint(sys.argv[3], expected_context={'protocol':'fresh-process-v1'})
summary = trainer.train_epoch(Rows(sys.argv[2]))
trainer.save_checkpoint(sys.argv[4], context={'protocol':'fresh-process-v1'})
open(sys.argv[5], 'w', encoding='utf-8').write(json.dumps(summary))
'''
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    root = Path(__file__).resolve().parents[1]
    environment['PYTHONPATH'] = str(root) + os.pathsep + environment.get('PYTHONPATH', '')
    result = subprocess.run([sys.executable, '-B', '-c', script, method, str(data_file),
                             str(checkpoint), str(output), str(summary_file)],
                            cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(summary_file.read_text(encoding='utf-8')) == expected_epoch
    assert_nested_equal(torch.load(expected, map_location='cpu', weights_only=True),
                        torch.load(output, map_location='cpu', weights_only=True))


def test_context_config_and_existing_output_are_rejected(dataset, tmp_path):
    trainer = MultiMNISTTrainer('ls', 3, batch_size=2)
    trainer.train_epoch(dataset)
    checkpoint = trainer.save_checkpoint(tmp_path / 'epoch.pt', context={'data': 'one'})
    with pytest.raises(FileExistsError):
        trainer.save_checkpoint(checkpoint, context={'data': 'one'})
    with pytest.raises(ValueError, match='context mismatch'):
        trainer.load_checkpoint(checkpoint, expected_context={'data': 'different'})
    other = MultiMNISTTrainer('ls', 3, batch_size=3)
    with pytest.raises(ValueError, match='configuration mismatch'):
        other.load_checkpoint(checkpoint, expected_context={'data': 'one'})


def test_interrupted_epoch_is_never_saved_as_completed(dataset, tmp_path):
    trainer = MultiMNISTTrainer('ls', 7, batch_size=2)
    def interrupt(event):
        with pytest.raises(RuntimeError, match='epoch boundary'):
            trainer.save_checkpoint(tmp_path / 'mid-epoch.pt')
        raise RuntimeError('deliberate interruption after successful update')
    with pytest.raises(RuntimeError, match='deliberate interruption'):
        trainer.train_epoch(dataset, on_update=interrupt)
    assert trainer.completed_epochs == 0 and trainer.global_updates == 1
    assert not (tmp_path / 'mid-epoch.pt').exists()
    with pytest.raises(RuntimeError, match='epoch boundary'):
        trainer.save_checkpoint(tmp_path / 'interrupted.pt')
    with pytest.raises(RuntimeError, match='interrupted epoch'):
        trainer.train_epoch(dataset)
