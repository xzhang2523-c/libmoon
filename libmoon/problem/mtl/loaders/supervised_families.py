"""Training-side MultiFashion and RF1 inputs with explicit source identities.

Dataset files are supplied locally. This module never downloads data or reads
MultiFashion's official test arrays into NumPy arrays.
"""
import codecs
from dataclasses import dataclass
import hashlib
from pathlib import Path
import pickle

import numpy as np
import torch


RF1_TARGETS = ('CHSI2_48H__0', 'NASI2_48H__0', 'EADM7_48H__0', 'SCLM7_48H__0',
               'CLKM7_48H__0', 'VALI2_48H__0', 'NAPM7_48H__0', 'DLDI4_48H__0')


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def array_sha256(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


class _ArrayPayload:
    def __init__(self, index):
        self.index, self.value = index, None

    def __setstate__(self, state):
        if len(state) != 5:
            raise ValueError('Unsupported numeric author-array encoding')
        _, shape, dtype, fortran, payload = state
        dtype = np.dtype(dtype)
        if dtype.kind not in 'uif':
            raise ValueError('Author data must contain numeric arrays')
        # The last two arrays are official test values. Their serialized byte
        # payload is skipped without constructing or inspecting their arrays.
        if self.index >= 2:
            return
        if isinstance(payload, str):
            payload = payload.encode('latin1')
        self.value = np.frombuffer(payload, dtype=dtype).reshape(shape, order='F' if fortran else 'C').copy()


class _TrainingOnlyUnpickler(pickle.Unpickler):
    def __init__(self, stream):
        super().__init__(stream, encoding='latin1')
        self.arrays = []

    def reconstruct(self, *_):
        value = _ArrayPayload(len(self.arrays))
        self.arrays.append(value)
        return value

    def find_class(self, module, name):
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == '_reconstruct':
            return self.reconstruct
        if module == 'numpy' and name in ('ndarray', 'dtype'):
            return getattr(np, name)
        if module == '_codecs' and name == 'encode':
            return codecs.encode
        raise pickle.UnpicklingError(f'Unsupported author-array global: {module}.{name}')


def load_multifashion_training(path, *, expected_rows=120000):
    """Load the author's first two arrays; preserve 36x36 pixels and label order.

    ``.pickle`` inputs must be the four-numeric-array author format. NPZ may
    contain trainX/trainLabel or a previously exported images/labels pair.
    Test keys in NPZ are never accessed. ``expected_rows=None`` is for explicit
    engineering fixtures, not a declaration of author-data equivalence.
    """
    path = Path(path)
    skipped = 0
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as saved:
            keys = ('trainX', 'trainLabel') if 'trainX' in saved.files else ('images', 'labels')
            images, labels = (saved[key].copy() for key in keys)
    elif path.suffix.lower() in ('.pickle', '.pkl'):
        with path.open('rb') as stream:
            reader = _TrainingOnlyUnpickler(stream)
            values = reader.load()
        if (not isinstance(values, (list, tuple)) or len(values) != 4 or len(reader.arrays) != 4
                or any(not isinstance(x, _ArrayPayload) for x in values)):
            raise ValueError('Expected the four-array author MultiFashion payload')
        images, labels = values[0].value, values[1].value
        if images is None or labels is None:
            raise ValueError('Author training arrays were not materialized')
        skipped = 2
    else:
        raise ValueError('Supply a local author pickle or numeric NPZ')
    images, labels = np.asarray(images), np.asarray(labels)
    if images.ndim not in (2, 3, 4) or images.shape[1:] not in ((1296,), (36, 36), (1, 36, 36)) or not len(images):
        raise ValueError('Expected nonempty 36x36 image rows')
    if expected_rows is not None and len(images) != expected_rows:
        raise ValueError('Author MultiFashion training row count differs')
    if images.dtype.kind not in 'uif' or not np.isfinite(images).all():
        raise ValueError('Expected finite numeric pixels')
    if labels.shape != (len(images), 2) or labels.dtype.kind not in 'ui' or ((labels < 0) | (labels > 9)).any():
        raise ValueError('Expected two integer garment labels in [0,9]')
    images = np.ascontiguousarray(images.reshape(-1, 1, 36, 36))
    labels = np.ascontiguousarray(labels, dtype=np.int64)
    return images, labels, dict(family='multifashion', source_file_sha256=file_sha256(path),
        training_rows=len(images), image_sha256=array_sha256(images), label_sha256=array_sha256(labels),
        source_label_columns=[0, 1], preprocessing='preserve_pixels_cast_float32_in_trainer',
        official_test_arrays_constructed=False, official_test_arrays_skipped=skipped)


class MultiFashionRows(torch.utils.data.Dataset):
    """Selected training-side rows, compatible with MultiMNISTTrainer.

    Use ``from_training_file`` to avoid constructing the author's test arrays.
    Row selection is explicit; this object does not infer an official split.
    """
    def __init__(self, images, labels, *, source_indices=None):
        images, labels = np.asarray(images), np.asarray(labels)
        if images.ndim != 4 or images.shape[1:] != (1, 36, 36) or not len(images):
            raise ValueError('Expected nonempty NCHW 36x36 images')
        if not np.isfinite(images).all() or labels.shape != (len(images), 2):
            raise ValueError('Invalid image/label arrays')
        if labels.dtype.kind not in 'ui' or ((labels < 0) | (labels > 9)).any():
            raise ValueError('Expected integer garment labels in [0,9]')
        # Convert numeric NumPy types before crossing into Torch: supported
        # PyTorch 2.2 builds cannot construct a tensor directly from uint16.
        # A private NumPy copy keeps the dataset independent of caller arrays.
        self.images = torch.from_numpy(np.array(images, dtype=np.float32, copy=True))
        self.labels = torch.from_numpy(np.array(labels, dtype=np.int64, copy=True))
        self.source_indices = np.arange(len(images), dtype=np.int64) if source_indices is None else np.asarray(source_indices, dtype=np.int64).copy()
        if self.source_indices.shape != (len(images),) or len(np.unique(self.source_indices)) != len(images):
            raise ValueError('Expected distinct source row IDs')

    @classmethod
    def from_training_file(cls, path, *, indices=None):
        images, labels, metadata = load_multifashion_training(path)
        selected = np.arange(len(images)) if indices is None else np.asarray(indices, dtype=np.int64)
        return cls(images[selected], labels[selected], source_indices=selected), metadata

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return dict(data=self.images[index], labels_l=self.labels[index, 0], labels_r=self.labels[index, 1])

    def task_names(self):
        return ['l', 'r']


@dataclass
class RegressionRows:
    x: torch.Tensor
    y: torch.Tensor
    source_indices: np.ndarray
    metadata: dict

    @classmethod
    def from_arrays(cls, x, y, *, source_indices=None, metadata=None):
        x, y = np.asarray(x), np.asarray(y)
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x) or y.shape[1] < 2:
            raise ValueError('Expected nonempty feature and multi-target matrices')
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Regression rows must be finite')
        indices = np.arange(len(x), dtype=np.int64) if source_indices is None else np.asarray(source_indices, dtype=np.int64)
        if indices.shape != (len(x),) or len(np.unique(indices)) != len(x):
            raise ValueError('Expected distinct source row IDs')
        return cls(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32),
                   indices.copy(), dict(metadata or {}))

    def __len__(self):
        return len(self.x)

    def subset(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        return RegressionRows.from_arrays(self.x[indices].numpy(), self.y[indices].numpy(),
            source_indices=self.source_indices[indices], metadata=self.metadata)


def load_rf1_training(path, *, expected_md5=None, expected_rows=9125):
    """Reproduce EPO's dropna, last-eight targets and 70/30 seed42 split.

    Source: EPOSearch 19f14dd, mtr/data/DataExploration.ipynb. No feature or
    target scaling is applied. Only the selected training rows are returned;
    the reserved rows are not used in development or inference evaluation.
    An OpenML mirror has its own file/version identity, recorded by the caller.
    """
    from scipy.io.arff import loadarff
    from sklearn.model_selection import train_test_split
    path = Path(path)
    if expected_md5:
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'md5').hexdigest() != expected_md5:
                raise ValueError('RF1 provider MD5 differs')
    records, _ = loadarff(path)
    names = records.dtype.names
    if len(names) != 72 or tuple(names[-8:]) != RF1_TARGETS:
        raise ValueError('RF1 feature/target schema differs from the locked source')
    if expected_rows is not None and len(records) != expected_rows:
        raise ValueError('RF1 raw row count differs')
    values = np.column_stack([records[name] for name in names]).astype(np.float64)
    valid = ~np.isnan(values).any(1)
    if not np.isfinite(values[valid]).all():
        raise ValueError('RF1 contains nonfinite values beyond source missing rows')
    clean_ids = np.flatnonzero(valid)
    train, heldout = train_test_split(clean_ids, test_size=.3, random_state=42)
    metadata = dict(family='rf1', source_file_sha256=file_sha256(path), raw_rows=len(records),
        missing_rows_removed=int((~valid).sum()), clean_rows=len(clean_ids), training_rows=len(train),
        reserved_rows=len(heldout), split_seed=42, reserved_fraction=.3,
        training_indices_sha256=array_sha256(train.astype('<i8')),
        reserved_indices_sha256=array_sha256(heldout.astype('<i8')),
        feature_names=list(names[:-8]), target_names=list(names[-8:]), preprocessing='raw_float32_no_scaling',
        reserved_rows_evaluated=False)
    return RegressionRows.from_arrays(values[train, :-8], values[train, -8:],
                                      source_indices=train, metadata=metadata)
