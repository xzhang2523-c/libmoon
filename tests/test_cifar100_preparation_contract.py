"""Offline generated archive exercises preparation without opening official test.

The fixture uses the production shape/class contract and its own archive digest.
It does not certify the identity or quality of the real CIFAR-100 data.
"""
import hashlib
import io
import json
import pickle
import shutil
import tarfile

import numpy as np
import pytest

from libmoon.problem.mtl.loaders import cifar100_loader as loader


def test_preparation_absent_or_corrupt_archive_cannot_create_data(tmp_path):
    with pytest.raises(FileNotFoundError, match='opt in'):
        loader.prepare_cifar100(tmp_path / 'missing')
    invalid = tmp_path / 'invalid.tar.gz'
    invalid.write_bytes(b'not-the-official-archive')
    with pytest.raises(ValueError, match='MD5'):
        loader.prepare_cifar100(tmp_path / 'corrupt', archive=invalid)
    assert not list(tmp_path.rglob('training.npz'))


def test_bad_download_preserves_partial_and_never_admits_archive(tmp_path, monkeypatch):
    def download(url, destination):
        assert url == loader.CIFAR100_URL
        destination.write_bytes(b'invalid-download')
    monkeypatch.setattr(loader.urllib.request, 'urlretrieve', download)
    with pytest.raises(ValueError, match='MD5'):
        loader.prepare_cifar100(tmp_path, download=True)
    assert (tmp_path / 'cifar-100-python.tar.gz.partial').read_bytes() == b'invalid-download'
    assert not (tmp_path / 'cifar-100-python.tar.gz').exists()
    assert not (tmp_path / 'tasks.json').exists()


def test_generated_full_shape_archive_train_only_split_statistics_and_reuse(tmp_path, monkeypatch):
    fine = np.repeat(np.arange(100), 500)
    pattern = np.arange(3 * 32 * 32).astype(np.uint8).reshape(3, 32, 32)
    images = np.broadcast_to(pattern, (50000, 3, 32, 32)).copy()
    images[:, :, 0, 0] = (np.arange(50000) % 256)[:, None]
    train = {b'data': images.reshape(50000, -1), b'fine_labels': fine.tolist(),
             b'coarse_labels': (fine // 5).tolist()}
    names = {b'fine_label_names': [f'fixture-fine-{i}'.encode() for i in range(100)],
             b'coarse_label_names': [f'fixture-task-{i}'.encode() for i in range(20)]}
    archive = tmp_path / 'generated.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for name, value in [('train', train), ('meta', names)]:
            data = pickle.dumps(value, protocol=4)
            member = tarfile.TarInfo('cifar-100-python/' + name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
        member = tarfile.TarInfo('cifar-100-python/test')
        member.size = 1
        tar.addfile(member, io.BytesIO(b'!'))
    del data, train, images
    # Patch only the expected identity of this explicitly generated archive.
    monkeypatch.setattr(loader, 'CIFAR100_MD5', hashlib.md5(archive.read_bytes()).hexdigest())
    requested = []
    original_extract = tarfile.TarFile.extractfile
    def extract(tar, member):
        requested.append(member)
        assert member in ('cifar-100-python/train', 'cifar-100-python/meta')
        return original_extract(tar, member)
    monkeypatch.setattr(tarfile.TarFile, 'extractfile', extract)
    def download(url, destination):
        shutil.copyfile(archive, destination)
    monkeypatch.setattr(loader.urllib.request, 'urlretrieve', download)
    root = tmp_path / 'prepared'
    metadata = loader.prepare_cifar100(root, download=True, split_seed=17)
    assert requested == ['cifar-100-python/train', 'cifar-100-python/meta']
    assert metadata['official_test_read'] is False and metadata['statistics_split'] == 'train_only'
    with np.load(root / 'training.npz', allow_pickle=False) as arrays:
        training, validation = arrays['train_indices'], arrays['val_indices']
        assert len(training) == 45000 and len(validation) == 5000
        assert not np.intersect1d(training, validation).size
        np.testing.assert_array_equal(np.sort(np.r_[training, validation]), np.arange(50000))
        np.testing.assert_array_equal(np.bincount(fine[training]), np.full(100, 450))
        np.testing.assert_array_equal(np.bincount(fine[validation]), np.full(100, 50))
        np.testing.assert_array_equal(arrays['task_ids'], fine // 5)
        np.testing.assert_array_equal(arrays['local_labels'], fine % 5)
    # Independent moment formula: only the first pixel varies across rows.
    first = (training % 256).astype(np.float64)
    base = pattern.astype(np.float64)
    total = base.sum((1, 2)) - base[:, 0, 0] + first.mean()
    square = np.square(base).sum((1, 2)) - base[:, 0, 0]**2 + np.square(first).mean()
    mean = total / 1024 / 255
    std = np.sqrt(square / 1024 / 255**2 - mean**2)
    np.testing.assert_allclose(metadata['mean'], mean, rtol=0, atol=1e-14)
    np.testing.assert_allclose(metadata['std'], std, rtol=0, atol=1e-14)
    assert loader.prepare_cifar100(root, split_seed=17) == metadata
    assert len(requested) == 2
    with pytest.raises(ValueError, match='split seed'):
        loader.prepare_cifar100(root, split_seed=18)
    original = json.loads((root / 'tasks.json').read_text())
    assert original == metadata
    with (root / 'training.npz').open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='hash mismatch'):
        loader.prepare_cifar100(root, split_seed=17)
