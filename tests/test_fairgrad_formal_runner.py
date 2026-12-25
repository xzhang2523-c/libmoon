"""FairGrad-only authorization, paired inputs, and interrupted epoch recovery."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from libmoon.model import cifar100_fairgrad_runner as fair
from libmoon.model import cifar100_runner as original
from libmoon.problem.mtl.loaders.cifar100_loader import CIFAR100Tasks, file_digest


@pytest.fixture
def data(tmp_path):
    root=tmp_path/'data'
    root.mkdir()
    fine=np.repeat(np.arange(100),2)
    images=np.random.default_rng(31).integers(0,256,(200,3,32,32),dtype=np.uint8)
    np.savez_compressed(root/'training.npz',images=images,fine=fine,task_ids=fine//5,
        local_labels=fine%5,train_indices=np.arange(0,200,2),val_indices=np.arange(1,200,2))
    metadata=dict(schema='libmoon.cifar100.coarse20.v1',split_seed=11,
        training_sha256=file_digest(root/'training.npz'),task_classes=np.arange(100).reshape(20,5).tolist(),
        mean=[.4,.5,.6],std=[.2,.3,.4],statistics_split='train_only')
    (root/'tasks.json').write_text(json.dumps(metadata),encoding='utf-8')
    return root,CIFAR100Tasks(root),CIFAR100Tasks(root,'val')


def config():
    return dict(run_id='engineering-fairgrad',method='fairgrad',seed=20,epochs=3,per_task_batch=5,
        milestone_epochs=[1,2,3],validation_epochs=[3],execution_identity='engineering-fixture',
        study_id=fair.STUDY_ID,formal_training=False)


def test_fairgrad_extension_keeps_original_guard_and_fixed_formal_scope():
    formal=dict(config(),run_id='cifar20-fairgrad-seed10',seed=10,epochs=100,per_task_batch=10,
        milestone_epochs=[25,50,75,100],validation_epochs=[25,50,75,100],formal_training=True,
        formal_training_authorized=True,paired_inputs_sha256='a'*64)
    assert fair.validate_fairgrad_config(formal)==formal
    with pytest.raises(ValueError,match='four-method'):original.validate_run_config(formal)
    with pytest.raises(ValueError,match='not authorized'):
        fair.validate_fairgrad_config(dict(formal,formal_training_authorized=False))
    with pytest.raises(ValueError,match='configuration mismatch'):
        fair.validate_fairgrad_config(dict(formal,epochs=99,milestone_epochs=[25,50,75,99],validation_epochs=[25,50,75,99]))
    with pytest.raises(ValueError,match='FairGrad only'):fair.validate_fairgrad_config(dict(formal,method='ls'))
    with pytest.raises(ValueError,match='requires CUDA'):
        fair.run_fairgrad(formal,'unused','unused',device='cpu')


def test_fairgrad_full_state_resume_preserves_failed_attempt(data,tmp_path):
    root,_,_=data
    cfg=config()
    control=tmp_path/'continuous'
    interrupted=tmp_path/'interrupted'
    expected=fair.run_fairgrad(cfg,root,control)

    def stop(event):
        if event['global_update']==2:raise RuntimeError('fixture interrupted after actual update')

    with pytest.raises(RuntimeError,match='fixture interrupted'):
        fair.run_fairgrad(cfg,root,interrupted,on_update=stop)
    failures=list((interrupted/'attempts').glob('*.failure.json'))
    assert len(failures)==1 and original._read(interrupted/'CURRENT.json')['epoch']==1
    actual=fair.run_fairgrad(cfg,root,interrupted,resume=True)
    left=torch.load(control/'milestones/epoch-003.pt',map_location='cpu',weights_only=True)
    right=torch.load(interrupted/'milestones/epoch-003.pt',map_location='cpu',weights_only=True)
    assert original._same(left,right)
    assert actual['final_model_digest']==expected['final_model_digest']
    assert actual['work_accounting']['committed_model_updates']==3
    assert actual['work_accounting']['extra_observed_updates']==1
    assert failures[0].exists()
    receipt=fair.verify_final_cpu_reload(interrupted,root)
    assert receipt['model_updates']==0 and receipt['logits_normalized_l2']==0
    assert receipt['logits_limit']==2e-4 and not receipt['official_test_used']


def test_pairing_file_and_epoch_streams_are_checked_before_acceptance(data,tmp_path):
    root,train,_=data
    cfg=config()
    control=tmp_path/'reference'
    fair.run_fairgrad(cfg,root,control)
    directory=tmp_path/'pairing'
    (directory/'initial').mkdir(parents=True)
    weights=directory/'initial/seed20.pt'
    shutil.copyfile(control/'initial_weights.pt',weights)
    epochs={}
    for path in (control/'boundaries').glob('*.json'):
        record=original._read(path)
        epochs[str(record['epoch'])]={k:record['fact'][k] for k in ('batch_order_sha256','augmentation_stream_sha256','new_updates','sample_count')}
    entry=dict(initial_sha256=file_digest(weights),model_digest=original._read(control/'INITIALIZATION.json')['model_digest'],
               train_identity=train.identity,epochs=epochs)
    path=directory/'PAIRED_INPUTS.json'
    path.write_text(json.dumps({'20':entry}),encoding='utf-8')
    paired=dict(cfg,paired_inputs_sha256=file_digest(path))
    actual=fair.run_fairgrad(paired,root,tmp_path/'paired',pairing_manifest=path)
    assert actual['final_model_digest']==original._read(control/'RESULT.json')['final_model_digest']
    entry['initial_sha256']='0'*64
    path.write_text(json.dumps({'20':entry}),encoding='utf-8')
    broken=dict(cfg,paired_inputs_sha256=file_digest(path))
    out=tmp_path/'bad-initial'
    with pytest.raises(ValueError,match='Initial weights file mismatch'):
        fair.run_fairgrad(broken,root,out,pairing_manifest=path)
    assert not list(out.glob('attempts/*.updates.jsonl'))
