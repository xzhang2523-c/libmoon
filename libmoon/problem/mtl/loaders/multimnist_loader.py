"""Load the 36 x 36, two-label datasets used by ParetoMTL.

NPZ training/validation inputs need ``trainX`` and ``trainLabel``; test inputs
need ``testX`` and ``testLabel``. Other NPZ members are not decoded. The
original four-array pickle format remains supported for
trusted, locally obtained author data. Loading never downloads, normalizes,
resizes or recombines images.
"""
from pathlib import Path
import pickle

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from libmoon.util.constant import root_name


_FILE_STEMS = {
    'mnist': ('multi_mnist', 'mnist'),
    'fashion': ('multi_fashion', 'fashion'),
    'fmnist': ('multi_fashion_and_mnist', 'fmnist'),
}


def _data_path(dataset, root):
    directory = (Path(root_name) / 'libmoon' / 'problem' / 'mtl' /
                 'mtl_data' / 'multimnist') if root is None else Path(root)
    if directory.suffix.lower() in ('.npz', '.pickle'):
        if not directory.is_file():
            raise FileNotFoundError(f'MultiMNIST data file does not exist: {directory}')
        return directory
    candidates = [directory / f'{stem}{suffix}'
                  for suffix in ('.npz', '.pickle')
                  for stem in _FILE_STEMS[dataset]]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    names = ', '.join(path.name for path in candidates)
    raise FileNotFoundError(f'No {dataset} MultiMNIST data in {directory}; expected {names}')


def _validate_arrays(images, labels, name):
    images, labels = np.asarray(images), np.asarray(labels)
    if images.ndim not in (2, 3, 4) or images.shape[1:] not in (
            (36 * 36,), (36, 36), (1, 36, 36)):
        raise ValueError(f'{name} images must have shape (N, 1296), (N, 36, 36), '
                         'or (N, 1, 36, 36)')
    if images.dtype.kind not in 'uif' or not np.isfinite(images).all():
        raise ValueError(f'{name} images must be finite numeric arrays')
    if labels.shape != (len(images), 2):
        raise ValueError(f'{name} labels must have shape (N, 2) matching the images')
    if labels.dtype.kind not in 'ui' or np.any((labels < 0) | (labels > 9)):
        raise ValueError(f'{name} labels must be integers in [0, 9]')
    return images.reshape(len(images), 1, 36, 36), labels


class MultiMNISTData(torch.utils.data.Dataset):
    """ParetoMTL image arrays with an optional deterministic row validation split.

    ``root`` accepts a directory or a concrete ``.npz``/``.pickle`` file. If
    omitted, the historical project data directory is used. NPZ files are
    preferred when both formats are present in a directory and are opened with
    ``allow_pickle=False``. Only use the legacy pickle route for trusted data.
    The historical default keeps 10% of training rows for validation; set
    ``val_size=0`` to retain all training rows. Requesting ``split='val'`` then
    raises an explicit error. Test rows are never part of this row split.
    Pixel values are preserved and converted to float32, without scaling.
    """

    def __init__(self, dataset, split, root=None, *, val_size=.1, split_seed=42):
        if dataset not in _FILE_STEMS:
            raise ValueError(f'Unknown MultiMNIST dataset: {dataset}')
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Unknown MultiMNIST split: {split}')
        if not isinstance(val_size, (int, float, np.number)) or not 0 <= val_size < 1:
            raise ValueError('val_size must be a fraction in [0, 1)')
        if split == 'val' and val_size == 0:
            raise ValueError('validation split is disabled when val_size=0')

        self.path = str(_data_path(dataset, root))
        self.dataset, self.split = dataset, split
        self.val_size, self.split_seed = float(val_size), split_seed
        if self.path.lower().endswith('.npz'):
            with np.load(self.path, allow_pickle=False) as arrays:
                selected_keys = ('testX', 'testLabel') if split == 'test' else ('trainX', 'trainLabel')
                missing = set(selected_keys) - set(arrays.files)
                if missing:
                    raise ValueError(f'MultiMNIST NPZ is missing arrays: {sorted(missing)}')
                images, labels = (arrays[key] for key in selected_keys)
        else:
            with open(self.path, 'rb') as handle:
                arrays = pickle.load(handle)
            if not isinstance(arrays, (tuple, list)) or len(arrays) != 4:
                raise ValueError('MultiMNIST pickle must contain four arrays')
            trainX, trainLabel, testX, testLabel = arrays
            images, labels = (testX, testLabel) if split == 'test' else (trainX, trainLabel)
        images, labels = _validate_arrays(images, labels, 'test' if split == 'test' else 'train')
        if split != 'test' and self.val_size:
            trainX, valX, trainLabel, valLabel = train_test_split(
                images, labels, test_size=self.val_size,
                random_state=self.split_seed)
            images, labels = (trainX, trainLabel) if split == 'train' else (valX, valLabel)
        # Convert only the selected split, without retaining float32 copies of
        # the other splits in each dataset instance.
        self.X = torch.from_numpy(images).float()
        self.y = torch.from_numpy(labels.astype(np.int64, copy=False))

    def __getitem__(self, index):
        return dict(data=self.X[index], labels_l=self.y[index, 0], labels_r=self.y[index, 1])

    def __len__(self):
        return len(self.X)

    def task_names(self):
        return ['l', 'r']

