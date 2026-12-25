"""CIFAR-100 as twenty known-task, five-class classification problems.

Preparation reads only the official training payload and metadata. The official
test payload is neither unpacked nor inspected by preparation/development.
"""
import hashlib
import json
from pathlib import Path
import pickle
import tarfile
import urllib.request

import numpy as np
import torch
from torch.nn import functional as F

CIFAR100_URL = 'https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz'
CIFAR100_MD5 = 'eb9058c3a382ffc7106e4002c42a8d85'


def file_digest(path, algorithm='sha256'):
    digest = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def prepare_cifar100(root, *, archive=None, download=False, split_seed=20261019):
    """Verify the official archive and prepare a fixed 450/50 split per fine class.

    Downloading is opt-in. Reuse an existing prepared root only when its recorded
    split seed and data hashes match. No official test data is read here.
    """
    root = Path(root)
    metadata = root / 'tasks.json'
    if metadata.exists():
        saved = json.loads(metadata.read_text(encoding='utf-8'))
        if saved['split_seed'] != split_seed:
            raise ValueError('Prepared directory uses a different split seed')
        CIFAR100Tasks(root, 'train')
        return saved
    root.mkdir(parents=True, exist_ok=True)
    archive = root / 'cifar-100-python.tar.gz' if archive is None else Path(archive)
    if not archive.exists():
        if not download:
            raise FileNotFoundError('Supply the official CIFAR-100 archive or opt in to download')
        temporary = archive.with_name(archive.name + '.partial')
        urllib.request.urlretrieve(CIFAR100_URL, temporary)
        if file_digest(temporary, 'md5') != CIFAR100_MD5:
            raise ValueError('CIFAR-100 archive does not match the official MD5')
        temporary.replace(archive)
    if file_digest(archive, 'md5') != CIFAR100_MD5:
        raise ValueError('CIFAR-100 archive does not match the official MD5')
    with tarfile.open(archive, 'r:gz') as tar:
        # No extractall and no test member read. The verified official archive
        # is the trusted source of these legacy pickle payloads.
        train = pickle.load(tar.extractfile('cifar-100-python/train'), encoding='bytes')
        names = pickle.load(tar.extractfile('cifar-100-python/meta'), encoding='bytes')
    images = np.asarray(train[b'data']).reshape(-1, 3, 32, 32)
    fine = np.asarray(train[b'fine_labels'], dtype=np.int64)
    coarse = np.asarray(train[b'coarse_labels'], dtype=np.int64)
    if images.shape != (50000, 3, 32, 32) or images.dtype != np.uint8:
        raise ValueError('Unexpected official training image shape/dtype')
    mapping = []
    for task in range(20):
        classes = np.unique(fine[coarse == task]).tolist()
        if len(classes) != 5:
            raise ValueError('Each coarse task must have exactly five fine classes')
        mapping.append(classes)
    generator = np.random.default_rng(split_seed)
    training, validation = [], []
    for label in range(100):
        indices = np.flatnonzero(fine == label)
        if len(indices) != 500 or len(np.unique(coarse[indices])) != 1:
            raise ValueError('Expected 500 training rows and one task per fine class')
        order = generator.permutation(indices)
        training.extend(order[:450].tolist()); validation.extend(order[450:].tolist())
    training, validation = np.sort(training), np.sort(validation)
    total = np.zeros(3, dtype=np.float64); square = total.copy(); pixels = 0
    for start in range(0, len(training), 500):
        values = images[training[start:start+500]].astype(np.float64) / 255.
        total += values.sum(axis=(0, 2, 3)); square += (values * values).sum(axis=(0, 2, 3))
        pixels += len(values) * 32 * 32
    mean = total / pixels; std = np.sqrt(square / pixels - mean * mean)
    local = np.empty(100, dtype=np.int64)
    for classes in mapping:
        for index, label in enumerate(classes): local[label] = index
    output = root / 'training.npz'
    if output.exists():
        raise FileExistsError('Refusing to replace partially prepared training data')
    np.savez_compressed(output, images=images, fine=fine, task_ids=coarse,
                        local_labels=local[fine], train_indices=training, val_indices=validation)
    details = dict(schema='libmoon.cifar100.coarse20.v1', source_url=CIFAR100_URL,
                   official_archive_md5=CIFAR100_MD5, archive_sha256=file_digest(archive),
                   archive_name=archive.name, split_seed=split_seed,
                   train_rows=45000, val_rows=5000, official_test_rows=10000,
                   training_sha256=file_digest(output), task_classes=mapping,
                   fine_names=[s.decode() for s in names[b'fine_label_names']],
                   task_names=[s.decode() for s in names[b'coarse_label_names']],
                   mean=mean.tolist(), std=std.tolist(), statistics_split='train_only',
                   train_per_fine=450, val_per_fine=50, official_test_read=False,
                   task_semantics='known_coarse_task_id_then_five_class_prediction')
    metadata.write_text(json.dumps(details, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return details


def image_transform(images, mean, std, *, generator=None, augment=False):
    """uint8 NCHW -> normalized float32; augmentation uses its own CPU RNG."""
    x = torch.as_tensor(images)
    if x.dtype != torch.uint8 or x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32):
        raise ValueError('Expected uint8 NCHW CIFAR images')
    x = x.float() / 255.
    if augment:
        if generator is None: raise ValueError('Training augmentation needs an explicit generator')
        padded = F.pad(x, (4, 4, 4, 4))
        offsets = torch.randint(0, 9, (len(x), 2), generator=generator)
        flips = torch.rand(len(x), generator=generator) < .5
        x = torch.stack([padded[i, :, int(a):int(a)+32, int(b):int(b)+32]
                         for i, (a, b) in enumerate(offsets)])
        x[flips] = x[flips].flip(-1)
    mean = torch.as_tensor(mean, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.as_tensor(std, dtype=torch.float32).reshape(1, 3, 1, 1)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Invalid channel normalization')
    return (x - mean) / std


class CIFAR100Tasks:
    """Prepared training/validation rows with local labels and known task IDs.

    Root is supplied by the user. Merely opening this class never downloads or
    reads the official test split. Each row belongs to exactly one task.
    """
    def __init__(self, root, split='train'):
        if split not in ('train', 'val'):
            raise ValueError('Development loader accepts train or val; official test is reserved')
        root = Path(root)
        self.metadata = json.loads((root/'tasks.json').read_text(encoding='utf-8'))
        m = self.metadata
        if m['schema'] != 'libmoon.cifar100.coarse20.v1': raise ValueError('Unsupported data schema')
        if file_digest(root/'training.npz') != m['training_sha256']: raise ValueError('Training data hash mismatch')
        with np.load(root/'training.npz', allow_pickle=False) as saved:
            indices = saved['train_indices' if split == 'train' else 'val_indices']
            self.images = saved['images'][indices]
            self.labels = saved['local_labels'][indices].astype(np.int64)
            self.task_ids = saved['task_ids'][indices].astype(np.int64)
            self.fine_labels = saved['fine'][indices].astype(np.int64)
            self.source_indices = indices.copy()
        self.split = split
        self.task_classes = m['task_classes'];self.n_tasks = len(self.task_classes)
        if self.n_tasks != 20 or any(len(c) != 5 for c in self.task_classes):
            raise ValueError('CIFAR coarse20 requires twenty five-class tasks')
        if (self.images.dtype != np.uint8 or tuple(self.images.shape[1:]) != (3,32,32)
                or self.labels.shape != (len(self.images),) or self.task_ids.shape != self.labels.shape
                or (self.labels < 0).any() or (self.labels >= 5).any()
                or (self.task_ids < 0).any() or (self.task_ids >= self.n_tasks).any()):
            raise ValueError('Invalid task data')
        mapped = np.asarray(self.task_classes)[self.task_ids, self.labels]
        if not np.array_equal(mapped, self.fine_labels): raise ValueError('Task/local/fine mapping mismatch')
        self.task_indices = [np.flatnonzero(self.task_ids == task) for task in range(self.n_tasks)]
        if not self.task_indices[0].size or len({len(x) for x in self.task_indices}) != 1:
            raise ValueError('Balanced training requires equal nonzero task counts')
        self.identity = _canonical_digest(dict(data_sha256=m['training_sha256'], split=split,
            source_indices=indices.tolist(), mean=m['mean'], std=m['std'], task_classes=self.task_classes))

    def __len__(self): return len(self.images)

    def batch(self, indices, *, augment=False, generator=None):
        return (image_transform(self.images[indices], self.metadata['mean'], self.metadata['std'],
                                augment=augment, generator=generator),
                torch.as_tensor(self.task_ids[indices], dtype=torch.long),
                torch.as_tensor(self.labels[indices], dtype=torch.long))
