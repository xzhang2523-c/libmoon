"""CPU checks on generated arrays; no author data download or training."""
import pickle

import numpy as np
import pytest
import torch

from libmoon.model.lenet import MultiLeNet
from libmoon.problem.mtl.loaders.multimnist_loader import MultiMNISTData
from libmoon.util.mtl import get_dataset, model_from_dataset


def _arrays(n_train=8, n_test=3):
    # Values above 255 and fractional test values expose implicit normalization
    # or integer conversion. The first pixel identifies each row after splitting.
    train = np.broadcast_to(np.arange(n_train, dtype=np.float32)[:, None, None],
                            (n_train, 36, 36)).copy()
    train[:, 1, 1] = 300.5
    test = np.full((n_test, 1296), 17.25, dtype=np.float32)
    labels = np.column_stack((np.arange(n_train) % 10, (np.arange(n_train) + 1) % 10))
    test_labels = np.column_stack((np.arange(n_test) % 10, np.arange(n_test) % 10))
    return train, labels, test, test_labels


def _write_npz(path, arrays=None):
    np.savez(path, **dict(zip(('trainX', 'trainLabel', 'testX', 'testLabel'),
                            _arrays() if arrays is None else arrays)))


def test_npz_explicit_root_dynamic_sizes_and_unchanged_pixels(tmp_path):
    path = tmp_path / 'multi_mnist.npz'
    arrays = _arrays()
    _write_npz(path, arrays)
    train = get_dataset('mnist', data_root=tmp_path, val_size=0)
    test = get_dataset('mnist', type='test', data_root=path, val_size=0)
    assert (len(train), len(test)) == (8, 3)
    assert train.X.shape == (8, 1, 36, 36)
    assert test.X.shape == (3, 1, 36, 36)
    torch.testing.assert_close(train.X[:, 0], torch.from_numpy(arrays[0]), rtol=0, atol=0)
    torch.testing.assert_close(test.X.flatten(1), torch.from_numpy(arrays[2]), rtol=0, atol=0)
    assert train[0]['labels_l'].dtype == torch.int64
    assert train[0]['labels_r'].item() == 1
    assert train.task_names() == ['l', 'r']
    with pytest.raises(ValueError, match='validation split is disabled'):
        MultiMNISTData('mnist', 'val', path, val_size=0)


def test_row_validation_split_is_deterministic_disjoint_and_configurable(tmp_path):
    path = tmp_path / 'mnist.npz'
    _write_npz(path)
    train = get_dataset('mnist', data_root=tmp_path, val_size=.25, split_seed=42)
    validation = get_dataset('mnist', type='val', data_root=path, val_size=.25, split_seed=42)
    repeated = MultiMNISTData('mnist', 'val', path, val_size=.25, split_seed=42)
    different = MultiMNISTData('mnist', 'val', path, val_size=.25, split_seed=7)
    assert (len(train), len(validation)) == (6, 2)
    torch.testing.assert_close(validation.X, repeated.X, rtol=0, atol=0)
    assert not torch.equal(validation.X, different.X)
    train_ids = set(train.X[:, 0, 0, 0].tolist())
    val_ids = set(validation.X[:, 0, 0, 0].tolist())
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(range(8))
    # The legacy default still reserves 10% of rows, with its fixed default seed.
    assert len(MultiMNISTData('mnist', 'val', path)) == 1


def test_author_and_legacy_pickle_names_and_npz_preference(tmp_path):
    author = tmp_path / 'multi_mnist.pickle'
    with author.open('wb') as handle:
        pickle.dump(_arrays(), handle)
    assert len(MultiMNISTData('mnist', 'test', tmp_path)) == 3
    legacy = tmp_path / 'mnist.pickle'
    author.rename(legacy)
    dataset = MultiMNISTData('mnist', 'train', tmp_path, val_size=0)
    assert dataset.path == str(legacy)
    _write_npz(tmp_path / 'mnist.npz', _arrays(n_train=5, n_test=2))
    dataset = MultiMNISTData('mnist', 'test', tmp_path)
    assert dataset.path.endswith('mnist.npz') and len(dataset) == 2


@pytest.mark.parametrize('invalid, message', [
    ('shape', 'images must have shape'),
    ('float_labels', 'labels must be integers'),
    ('label_range', 'labels must be integers'),
    ('label_columns', 'labels must have shape'),
])
def test_npz_rejects_incompatible_images_or_labels(tmp_path, invalid, message):
    arrays = list(_arrays())
    if invalid == 'shape':
        arrays[0] = np.zeros((8, 28, 28), dtype=np.float32)
    elif invalid == 'float_labels':
        arrays[1] = arrays[1].astype(np.float32)
    elif invalid == 'label_range':
        arrays[1][0, 0] = 10
    else:
        arrays[1] = arrays[1][:, :1]
    path = tmp_path / 'invalid.npz'
    _write_npz(path, arrays)
    with pytest.raises(ValueError, match=message):
        MultiMNISTData('mnist', 'train', path, val_size=0)


def test_npz_never_loads_object_arrays(tmp_path):
    arrays = list(_arrays())
    arrays[0] = arrays[0].astype(object)
    path = tmp_path / 'object.npz'
    _write_npz(path, arrays)
    with pytest.raises(ValueError, match='Object arrays cannot be loaded'):
        MultiMNISTData('mnist', 'train', path, val_size=0)


def test_train_and_validation_never_decode_test_members(tmp_path):
    images,labels,_,_=_arrays()
    path=tmp_path/'train-only-safe.npz'
    # A test member that cannot be decoded with allow_pickle=False exposes an
    # accidental read. It is a generated sentinel, not official test data.
    np.savez(path,trainX=images,trainLabel=labels,testX=np.array([object()],dtype=object))
    assert len(MultiMNISTData('mnist','train',path,val_size=.25))==6
    assert len(MultiMNISTData('mnist','val',path,val_size=.25))==2
    only=tmp_path/'train-only.npz';np.savez(only,trainX=images,trainLabel=labels)
    assert len(MultiMNISTData('mnist','train',only,val_size=0))==8


def test_author_model_shape_parameter_count_and_two_heads():
    model = model_from_dataset('mnist', architecture='pmtl_2019')
    assert model.architecture == 'pmtl_2019'
    assert model.input_dim == (1, 36, 36)
    assert sum(p.numel() for p in model.parameters()) == 31910
    assert isinstance(model.shared[1], torch.nn.ReLU)
    assert model.shared[0].kernel_size == (9, 9)
    assert model.shared[7].in_features == 500
    images = torch.rand(2, 1, 36, 36, generator=torch.Generator().manual_seed(5))
    tensor_outputs = model(images)
    dict_outputs = model({'data': images})
    assert list(tensor_outputs) == ['logits_l', 'logits_r']
    for name in tensor_outputs:
        assert tensor_outputs[name].shape == (2, 10)
        torch.testing.assert_close(tensor_outputs[name], dict_outputs[name])
    assert model.private_left.weight is not model.private_right.weight
    assert set(model.private_params()) == {name for name, _ in model.named_parameters()
                                           if name.startswith('private_')}


def test_legacy_model_keeps_checkpoint_schema_and_default_alias():
    # The schema predates the architecture option; this is deliberately fixed
    # rather than generated from the new model's own state_dict.
    shapes = {
        'shared.0.weight': (10, 1, 5, 5), 'shared.0.bias': (10,),
        'shared.3.weight': (20, 10, 5, 5), 'shared.3.bias': (20,),
        'shared.7.weight': (50, 720), 'shared.7.bias': (50,),
        'private_left.weight': (10, 50), 'private_left.bias': (10,),
        'private_right.weight': (10, 50), 'private_right.bias': (10,),
    }
    checkpoint = {name: torch.zeros(shape) for name, shape in shapes.items()}
    model = MultiLeNet((1, 36, 36))
    assert model.architecture == 'legacy'
    assert sum(p.numel() for p in model.parameters()) == 42350
    assert isinstance(model.shared[1], torch.nn.MaxPool2d)
    model.load_state_dict(checkpoint, strict=True)
    alias = model_from_dataset('mnist')
    alias.load_state_dict(checkpoint, strict=True)
    assert alias.architecture == 'legacy'
    with pytest.raises(RuntimeError, match='size mismatch'):
        MultiLeNet((1, 36, 36), architecture='pmtl_2019').load_state_dict(checkpoint, strict=True)
