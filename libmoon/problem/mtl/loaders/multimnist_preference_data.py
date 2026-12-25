"""Training-side development rows; never load the author's official test arrays."""
import hashlib
from pathlib import Path

import numpy as np
import torch


class MultiMNISTRows(torch.utils.data.Dataset):
    def __init__(self,images,labels):
        images = np.asarray(images)
        labels = np.asarray(labels)
        if images.shape[1:] not in [(1296,),(36,36),(1,36,36)] or not len(images):
            raise ValueError('Nonempty 36x36 MultiMNIST images required')
        if images.dtype.kind not in 'uif' or not np.isfinite(images).all():
            raise ValueError('Finite numeric image arrays required')
        if labels.shape!=(len(images),2) or labels.dtype.kind not in 'ui' or ((labels<0)|(labels>9)).any():
            raise ValueError('Two integer digit labels per image required')
        self.images = torch.from_numpy(np.ascontiguousarray(images.reshape(-1,1,36,36))).float()
        self.labels = torch.from_numpy(np.ascontiguousarray(labels,dtype=np.int64))

    def __len__(self):
        return len(self.images)

    def __getitem__(self,index):
        return dict(data=self.images[index],labels_l=self.labels[index,0],labels_r=self.labels[index,1])


def _digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def load_preference_development(path,*,train_indices=None,validation_indices=None,
                               train_rows=1024,validation_rows=256,split_seed=17):
    """Read only trainX/trainLabel, using explicit or seeded disjoint row indices.

    Pixels stay in their supplied scale and become float32. Optional explicit
    indices enable reuse of a previous training-side development split. The
    official testX/testLabel keys are neither decoded nor evaluated.
    """
    path = Path(path)
    with np.load(path,allow_pickle=False) as values:
        images = values['trainX']
        labels = values['trainLabel']
    if len(images)!=len(labels):
        raise ValueError('Training image/label count mismatch')
    if (train_indices is None)!=(validation_indices is None):
        raise ValueError('Supply both training and validation indices')
    if train_indices is None:
        if any(type(value) is not int or value<1 for value in [train_rows,validation_rows]):
            raise ValueError('Positive training/validation row counts required')
        if type(split_seed) is not int or not 0<=split_seed<2**32:
            raise ValueError('uint32 split seed required')
        if train_rows+validation_rows>len(images):
            raise ValueError('Development split exceeds the supplied training rows')
        order = np.random.default_rng(split_seed).permutation(len(images))
        train_indices=order[:train_rows];validation_indices=order[train_rows:train_rows+validation_rows]
    selected = []
    for values in [train_indices,validation_indices]:
        array = np.asarray(values)
        if array.ndim!=1 or array.dtype.kind not in 'iu' or not len(array) or (array<0).any() or (array>=len(images)).any():
            raise ValueError('Nonempty in-range integer row indices required')
        array = array.astype('<i8')
        if len(np.unique(array))!=len(array):
            raise ValueError('Development row indices must be unique')
        selected.append(array)
    first,second = selected
    if np.intersect1d(first,second).size:
        raise ValueError('Training and validation rows overlap')
    train = MultiMNISTRows(images[first],labels[first])
    validation = MultiMNISTRows(images[second],labels[second])
    manifest = dict(source_array_keys=['trainX','trainLabel'],official_test_decoded=False,
        total_author_training_rows=len(images),train_rows=len(train),validation_rows=len(validation),
        train_indices_sha256=_digest(first),validation_indices_sha256=_digest(second),
        train_images_sha256=_digest(images[first]),train_labels_sha256=_digest(labels[first]),
        validation_images_sha256=_digest(images[second]),validation_labels_sha256=_digest(labels[second]),
        preprocessing='preserve_array_float32',training_validation_disjoint=True)
    return train,validation,manifest
