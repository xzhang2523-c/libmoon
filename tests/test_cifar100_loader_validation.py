"""Malformed development caches and preprocessing fail without official test access."""
import hashlib
import json

import numpy as np
import pytest
import torch

from libmoon.problem.mtl.loaders import cifar100_loader as loader


def write_cache(root,kind):
    fine=np.repeat(np.arange(100),2)
    arrays=dict(images=np.zeros((200,3,32,32),dtype=np.uint8),fine=fine,
        task_ids=fine//5,local_labels=fine%5,train_indices=np.arange(0,200,2),val_indices=np.arange(1,200,2))
    metadata=dict(schema='libmoon.cifar100.coarse20.v1',task_classes=np.arange(100).reshape(20,5).tolist(),
        mean=[.4,.5,.6],std=[.2,.3,.4])
    if kind=='schema':metadata['schema']='unsupported'
    elif kind=='tasks':metadata['task_classes']=metadata['task_classes'][:-1]
    elif kind=='classes':metadata['task_classes'][0]=[0,1,2,3]
    elif kind=='labels':arrays['local_labels'][0]=5
    elif kind=='task_ids':arrays['task_ids'][0]=20
    elif kind=='mapping':arrays['fine'][0]=99
    elif kind=='layout':arrays['images']=arrays['images'].transpose(0,2,3,1)
    elif kind=='dtype':arrays['images']=arrays['images'].astype(np.float32)
    elif kind=='balance':arrays['train_indices']=arrays['train_indices'][1:]
    np.savez_compressed(root/'training.npz',**arrays)
    metadata['training_sha256']=hashlib.sha256((root/'training.npz').read_bytes()).hexdigest()
    if kind=='digest':metadata['training_sha256']='0'*64
    (root/'tasks.json').write_text(json.dumps(metadata),encoding='utf8')


@pytest.mark.parametrize('kind',['schema','tasks','classes','labels','task_ids','mapping','layout','dtype','balance','digest'])
def test_invalid_development_cache_is_rejected(tmp_path,kind):
    write_cache(tmp_path,kind)
    with pytest.raises(ValueError,match='schema|requires|Invalid task|mapping|Balanced|hash mismatch'):
        loader.CIFAR100Tasks(tmp_path)


@pytest.mark.parametrize('split',['test','validation',''])
def test_reserved_or_unknown_split_is_rejected_before_data_access(tmp_path,monkeypatch,split):
    def forbid(*args,**kwargs):raise AssertionError('Reserved split reached data access')
    monkeypatch.setattr(loader,'file_digest',forbid)
    with pytest.raises(ValueError,match='official test is reserved'):
        loader.CIFAR100Tasks(tmp_path/'absent',split)


@pytest.mark.parametrize('kind',['dtype','layout','missing_generator','mean_nan','std_zero','std_negative'])
def test_bad_transform_requests_do_not_return_training_inputs(kind):
    images=np.zeros((2,3,32,32),dtype=np.uint8);mean=[.4,.5,.6];std=[.2,.3,.4]
    if kind=='dtype':images=images.astype(np.float32)
    elif kind=='layout':images=images.transpose(0,2,3,1)
    elif kind=='mean_nan':mean[0]=np.nan
    elif kind=='std_zero':std[0]=0.
    elif kind=='std_negative':std[0]=-1.
    with pytest.raises(ValueError,match='Expected uint8|explicit generator|channel normalization'):
        loader.image_transform(images,mean,std,augment=kind=='missing_generator')


def test_empty_inference_batch_preserves_shape_without_augmentation():
    result=loader.image_transform(np.zeros((0,3,32,32),dtype=np.uint8),[.4,.5,.6],[.2,.3,.4])
    assert result.shape==(0,3,32,32) and result.dtype==torch.float32
