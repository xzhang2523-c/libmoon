"""CPU engineering fixtures; these are not author-data training results."""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from libmoon.model.lenet import MultiLeNet
from libmoon.model.multimnist_predictor import (
    MultiMNISTPredictor,
    evaluate_multimnist,
    save_multimnist_bundle,
)


class ImageFixture(Dataset):
    def __init__(self, count=7):
        self.images = torch.randn(count, 1, 36, 36)
        self.left = torch.arange(count) % 10
        self.right = (torch.arange(count) + 2) % 10

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return dict(data=self.images[index], labels_l=self.left[index], labels_r=self.right[index])


class IndexedLogits(nn.Module):
    """Deterministic logits isolate metric aggregation from model numerics."""
    def __init__(self):
        super().__init__()
        left = torch.full((7, 10), -2.0)
        right = torch.full((7, 10), -3.0)
        left[torch.arange(7), torch.arange(7)] = torch.arange(7).float()
        right[torch.arange(7), (torch.arange(7) + 2) % 10] = 1.0
        # The last short batch deliberately has different accuracy and CE.
        left[6, 1] = 12.0
        right[6, 1] = 10.0
        self.register_buffer('left', left)
        self.register_buffer('right', right)
        self.child = nn.Dropout()
        self.calls = []

    def forward(self, data):
        assert not torch.is_grad_enabled()
        assert all(not module.training for module in self.modules())
        index = data[:, 0, 0, 0].long()
        self.calls.append(len(index))
        return dict(logits_l=self.left[index], logits_r=self.right[index])


def test_evaluation_uses_all_rows_independent_metrics_and_restores_mixed_modes():
    data = ImageFixture()
    data.images.zero_()
    data.images[:, 0, 0, 0] = torch.arange(7)
    model = IndexedLogits().train()
    model.child.eval()
    previous = [module.training for module in model.modules()]
    result = evaluate_multimnist(model, DataLoader(data, batch_size=3, shuffle=False))
    assert result['count'] == 7 and model.calls == [3, 3, 1]
    assert result['CE_l'] == pytest.approx(F.cross_entropy(model.left.double(), data.left).item(), abs=1e-14)
    assert result['CE_r'] == pytest.approx(F.cross_entropy(model.right.double(), data.right).item(), abs=1e-14)
    assert result['acc_l'] == result['acc_r'] == pytest.approx(6 / 7)
    assert result['mean_acc'] == result['min_acc'] == pytest.approx(6 / 7)
    assert [module.training for module in model.modules()] == previous
    json.dumps(result, allow_nan=False)


def test_evaluation_empty_and_error_restore_all_modes():
    model = IndexedLogits().train()
    model.child.eval()
    previous = [module.training for module in model.modules()]
    with pytest.raises(ValueError, match='empty'):
        evaluate_multimnist(model, DataLoader(ImageFixture(0), batch_size=3))
    assert [module.training for module in model.modules()] == previous
    with pytest.raises(ValueError, match='NCHW'):
        evaluate_multimnist(model, [dict(data=torch.zeros(2, 36, 36))])
    assert [module.training for module in model.modules()] == previous


@pytest.mark.parametrize('architecture', ['legacy', 'pmtl_2019'])
def test_bundle_roundtrip_logits_metrics_and_no_source_data(tmp_path, architecture):
    dataset = ImageFixture(5)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = MultiLeNet([1, 36, 36], architecture=architecture).float().train()
    model.shared[0].eval()
    modes = [module.training for module in model.modules()]
    expected_metrics = evaluate_multimnist(model, loader)
    with torch.no_grad():
        expected_logits = {key: value.numpy() for key, value in model(dataset.images).items()}
    path = save_multimnist_bundle(model, tmp_path / 'bundle', metadata={
        'data_provenance': {'kind': 'generated_cpu_fixture', 'source_path': 'absent/data.npz'},
        'method_identity': 'untrained_fixture',
    })
    assert [module.training for module in model.modules()] == modes
    assert sorted(item.name for item in path.iterdir()) == ['metadata.json', 'weights.pt']
    predictor = MultiMNISTPredictor.load(path)
    assert next(predictor.network.parameters()).device.type == 'cpu'
    assert not predictor.network.training
    assert predictor.metadata['architecture'] == architecture
    assert predictor.metadata['preprocessing'] == 'preserve_array_float32'
    # Input values are preserved, including values outside [0, 1].
    actual = predictor.predict(dataset.images.numpy(), batch_size=2)
    for key in actual:
        assert actual[key].dtype == np.float32 and actual[key].shape == (5, 10)
        np.testing.assert_allclose(actual[key], expected_logits[key], atol=1e-6, rtol=1e-6)
    assert predictor.evaluate(loader) == expected_metrics
    assert not (tmp_path / 'absent').exists()
    with pytest.raises(FileExistsError):
        save_multimnist_bundle(model, path)


def test_bundle_reloads_in_new_cpu_process_without_dataset_location(tmp_path):
    model = MultiLeNet([1, 36, 36], architecture='pmtl_2019').float()
    dataset = ImageFixture(5)
    path = save_multimnist_bundle(model, tmp_path / 'bundle')
    predictor = MultiMNISTPredictor.load(path)
    expected = predictor.predict(dataset.images, batch_size=2)
    expected_metrics = predictor.evaluate(DataLoader(dataset, batch_size=2))
    inputs = tmp_path / 'inputs.npz'
    np.savez(inputs, data=dataset.images.numpy(), left=dataset.left.numpy(), right=dataset.right.numpy())
    empty_cwd = tmp_path / 'empty-working-directory'
    empty_cwd.mkdir()
    code = textwrap.dedent('''
        import json
        from pathlib import Path
        import sys
        import numpy as np
        import torch
        from libmoon.model.multimnist_predictor import MultiMNISTPredictor
        torch.set_num_threads(1)
        bundle, inputs, output = map(Path, sys.argv[1:])
        predictor = MultiMNISTPredictor.load(bundle)
        assert next(predictor.network.parameters()).device.type == 'cpu'
        with np.load(inputs, allow_pickle=False) as arrays:
            data = arrays['data']
            left, right = arrays['left'], arrays['right']
        result = predictor.predict(data, batch_size=2)
        np.savez(output.with_suffix('.npz'), **result)
        batches = [dict(data=data[start:start+2], labels_l=left[start:start+2], labels_r=right[start:start+2])
                   for start in range(0, len(data), 2)]
        output.with_suffix('.json').write_text(json.dumps(predictor.evaluate(batches)))
    ''')
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1')
    env['PYTHONPATH'] = str(root) + os.pathsep + env.get('PYTHONPATH', '')
    output = tmp_path / 'reloaded'
    completed = subprocess.run([sys.executable, '-c', code, str(path), str(inputs), str(output)],
                               cwd=empty_cwd, env=env, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    with np.load(output.with_suffix('.npz'), allow_pickle=False) as actual:
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    assert json.loads(output.with_suffix('.json').read_text()) == expected_metrics
    assert predictor.metadata['data_provenance'] == predictor.metadata['method_identity'] == 'unknown'


def test_bundle_rejects_recipe_override_and_damaged_weights_before_inference(tmp_path):
    model = MultiLeNet([1, 36, 36]).float()
    with pytest.raises(ValueError, match='override'):
        save_multimnist_bundle(model, tmp_path / 'override', metadata={'preprocessing': 'divide_by_255'})
    assert not (tmp_path / 'override').exists()
    path = save_multimnist_bundle(model, tmp_path / 'bundle')
    with (path / 'weights.pt').open('ab') as handle:
        handle.write(b'damaged')
    with pytest.raises(ValueError, match='checksum'):
        MultiMNISTPredictor.load(path)


@pytest.mark.parametrize('batch_size', [0, -1, True, 1.5])
def test_prediction_rejects_invalid_batch_size(tmp_path, batch_size):
    model = MultiLeNet([1, 36, 36]).float()
    predictor = MultiMNISTPredictor.load(save_multimnist_bundle(model, tmp_path / 'bundle'))
    with pytest.raises(ValueError, match='batch_size'):
        predictor.predict(torch.zeros(2, 1, 36, 36), batch_size=batch_size)
