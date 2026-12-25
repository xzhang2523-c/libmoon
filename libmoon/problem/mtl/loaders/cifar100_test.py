"""Explicit official-test preparation, separate from training/validation data."""
import json
from pathlib import Path
import pickle
import tarfile

import numpy as np

from libmoon.problem.mtl.loaders.cifar100_loader import (
    CIFAR100_MD5, CIFAR100Tasks, _canonical_digest, file_digest,
)


def _decode_test(payload, metadata):
    images = np.asarray(payload[b'data'])
    fine = np.asarray(payload[b'fine_labels'], dtype=np.int64)
    tasks = np.asarray(payload[b'coarse_labels'], dtype=np.int64)
    classes = np.asarray(metadata['task_classes'], dtype=np.int64)
    if classes.shape != (20, 5) or sorted(classes.ravel().tolist()) != list(range(100)):
        raise ValueError('Invalid training task mapping')
    if images.dtype != np.uint8 or images.shape != (10000, 3072):
        raise ValueError('Expected 10000 official test images')
    if fine.shape != (10000,) or tasks.shape != fine.shape:
        raise ValueError('Invalid official test labels')
    if (fine < 0).any() or (fine >= 100).any() or (tasks < 0).any() or (tasks >= 20).any():
        raise ValueError('Official test labels out of range')
    if not np.array_equal(np.bincount(fine, minlength=100), np.full(100, 100)):
        raise ValueError('Expected 100 test rows per fine class')
    task_of_fine = np.empty(100, dtype=np.int64)
    local_of_fine = np.empty(100, dtype=np.int64)
    for task, row in enumerate(classes):
        task_of_fine[row] = task
        local_of_fine[row] = np.arange(5)
    if not np.array_equal(task_of_fine[fine], tasks):
        raise ValueError('Official test coarse/fine mapping differs from training')
    return dict(images=images.reshape(10000, 3, 32, 32), fine=fine, task_ids=tasks,
                local_labels=local_of_fine[fine], source_indices=np.arange(10000))


def prepare_cifar100_test(training_root, output_root, *, archive):
    """Read test explicitly after final model identities are fixed.

    This creates a separate directory and never changes training metadata or
    normalization. There is no download or call from ordinary preparation.
    """
    training_root, output_root, archive = map(Path, (training_root, output_root, archive))
    if output_root.exists(): raise FileExistsError(output_root)
    metadata_path = training_root/'tasks.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if metadata.get('schema') != 'libmoon.cifar100.coarse20.v1' or metadata.get('statistics_split') != 'train_only':
        raise ValueError('Expected training-only CIFAR metadata')
    if file_digest(archive, 'md5') != CIFAR100_MD5 or file_digest(archive) != metadata['archive_sha256']:
        raise ValueError('Official test archive differs from verified training archive')
    with tarfile.open(archive, 'r:gz') as tar:
        payload = pickle.load(tar.extractfile('cifar-100-python/test'), encoding='bytes')
    arrays = _decode_test(payload, metadata)
    output_root.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output_root/'test.npz', **arrays)
    record = dict(schema='libmoon.cifar100.official_test.v1',
                  training_metadata=metadata, training_metadata_sha256=file_digest(metadata_path),
                  archive_sha256=file_digest(archive), official_archive_md5=CIFAR100_MD5,
                  test_sha256=file_digest(output_root/'test.npz'), rows=10000,
                  per_task_rows=500, statistics_split='train_only', official_test_read=True)
    (output_root/'official-test.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return record


class CIFAR100OfficialTest(CIFAR100Tasks):
    """Known-task test rows using unchanged train-only normalization."""
    def __init__(self, root, *, expected_training_metadata_sha256=None):
        root = Path(root)
        record = json.loads((root/'official-test.json').read_text(encoding='utf-8'))
        if record.get('schema') != 'libmoon.cifar100.official_test.v1':
            raise ValueError('Unsupported official test schema')
        if expected_training_metadata_sha256 is not None and record['training_metadata_sha256'] != expected_training_metadata_sha256:
            raise ValueError('Test/training metadata binding mismatch')
        if file_digest(root/'test.npz') != record['test_sha256']:
            raise ValueError('Official test data hash mismatch')
        self.metadata = record['training_metadata']
        self.task_classes = self.metadata['task_classes']
        with np.load(root/'test.npz', allow_pickle=False) as saved:
            payload = {b'data': saved['images'].reshape(-1, 3072), b'fine_labels': saved['fine'],
                       b'coarse_labels': saved['task_ids']}
            arrays = _decode_test(payload, self.metadata)
            if not np.array_equal(saved['local_labels'], arrays['local_labels']) or not np.array_equal(saved['source_indices'], arrays['source_indices']):
                raise ValueError('Official test local labels or source order mismatch')
        self.images, self.labels = arrays['images'], arrays['local_labels']
        self.task_ids, self.fine_labels = arrays['task_ids'], arrays['fine']
        self.source_indices, self.n_tasks, self.split = arrays['source_indices'], 20, 'test'
        self.task_indices = [np.flatnonzero(self.task_ids == t) for t in range(20)]
        self.identity = _canonical_digest(dict(test_sha256=record['test_sha256'],
            training_metadata_sha256=record['training_metadata_sha256'], split='official_test',
            mean=self.metadata['mean'], std=self.metadata['std'], task_classes=self.task_classes))
