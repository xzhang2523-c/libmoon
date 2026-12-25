from pathlib import Path
from types import SimpleNamespace
import copy
import json
import numpy as np
import pytest
import torch
import scripts.tabular_trial as trial
from scripts.tabular_checkpoint import dataset_identity,restore_checkpoint
from scripts.tabular_validation import evaluate_validation
from scripts.audit_tabular_validation import audit_validation
from scripts.audit_tabular_training import audit_training_records
from scripts.audit_tabular_trial import audit_trial
from scripts.audit_tabular_trajectory import audit_epoch_trajectory


def audit_training(folder,train,config,scheme='preference_conditioned'):
    identity=dict(dataset='credit',scheme=scheme,seed=73,learning_rate=.001,
                  phase='calibration',protocol_digest='test-only')
    return audit_training_records(folder,train=train,expected_identity=identity,expected_config=config)


def audit_all(folder,train,val,config,scheme='preference_conditioned',replay=False):
    identity=dict(dataset='credit',scheme=scheme,seed=73,learning_rate=.001,
                  phase='calibration',protocol_digest='test-only')
    return audit_trial(folder,train=train,validation=val,expected_identity=identity,expected_config=config,replay_completed_training=replay)


def fixture():
    root=Path(__file__).resolve().parents[1]
    config=json.loads((root/'docs/evaluation_protocol.json').read_text())['tabular']
    config.update(device='cpu',batch_size=4,max_development_epochs=2)
    train=SimpleNamespace(split='train',x=torch.randn(8,3),y=torch.tensor([0,1]*4),s=torch.tensor([0,0,1,1]*2),
                          row_indices=np.arange(8),feature_names=['a','b','c'])
    val=copy.copy(train);val.split='val';val.row_indices=np.arange(8)+100;val.x=torch.randn(8,3)
    return config,train,val


@pytest.mark.parametrize('scheme',['preference_conditioned','independent_fixed_preference_bank'])
def test_complete_two_epoch_trial_and_full_eleven_model_bank(tmp_path,scheme):
    config,train,val=fixture();folder=tmp_path/'trial'
    result=trial.run_trial(train,val,dataset_name='credit',scheme=scheme,seed=73,learning_rate=.001,
                           config=config,folder=folder,phase='calibration',protocol_digest='test-only')
    assert result['status']=='completed',result
    assert audit_training(folder,train,config,scheme)['status']=='validated'
    whole_audit=audit_all(folder,train,val,config,scheme,replay=True)
    assert whole_audit['status']=='completed_evidence_validated'
    assert whole_audit['objective_and_optimizer_trajectory_verified'] is True
    assert len(whole_audit['completed_epoch_trajectory_audits'])==2
    n=1 if scheme=='preference_conditioned' else 11
    assert result['model_count']==n and result['completed_epochs']==2
    assert result['completed_optimizer_updates']==4*n and result['completed_training_examples']==16*n
    assert result['validation_forward_examples']==176 and len(result['validation_records'])==2
    prefs=[[p,1-p] for p in config['preference_first_coordinates']]
    for epoch in (1,2):
        audited=audit_validation(folder/f'epoch-{epoch:03d}',expected_dataset=val,expected_preferences=prefs)
        assert audited['status']=='validated'
        assert audited['selection_hv']==pytest.approx(result['validation_records'][epoch-1]['selection_hv'])
    expected=dict(epoch_completed=2,seed=73,batch_size=4,scheme=scheme,preferences=prefs,learning_rate=.001)
    assert all(r['completed_optimizer_updates']==2*n for r in whole_audit['completed_epoch_trajectory_audits'])
    models,_,_=restore_checkpoint(folder/'epoch-002/checkpoint',expected_protocol_digest='test-only',
                                  expected_data_identity={'train':dataset_identity(train),'val':dataset_identity(val)},expected_training=expected)
    predicted=evaluate_validation(models,val,prefs,batch_size=4)
    with np.load(folder/'epoch-002/validation.npz') as saved:
        np.testing.assert_array_equal(saved['logits'],predicted['logits'])
    with pytest.raises(FileExistsError):
        trial.run_trial(train,val,dataset_name='credit',scheme=scheme,seed=73,learning_rate=.001,
                        config=config,folder=folder,phase='calibration',protocol_digest='test-only')


def test_failure_preserves_completed_minibatch_prefix(tmp_path,monkeypatch):
    config,train,val=fixture();original=trial.train_epoch
    def injected(*args,**kwargs):
        recorder=kwargs['on_batch']
        def callback(batch):
            recorder(batch)
            raise RuntimeError('injected after one completed optimizer update')
        kwargs['on_batch']=callback
        return original(*args,**kwargs)
    monkeypatch.setattr(trial,'train_epoch',injected)
    result=trial.run_trial(train,val,dataset_name='credit',scheme='preference_conditioned',seed=73,learning_rate=.001,
                           config=config,folder=tmp_path/'failed',phase='calibration',protocol_digest='test-only')
    assert result['status']=='algorithm_error' and result['completed_epochs']==0
    assert result['completed_optimizer_updates']==1 and result['completed_training_examples']==4
    assert audit_training(tmp_path/'failed',train,config)['completed_optimizer_updates']==1
    assert audit_all(tmp_path/'failed',train,val,config)['status']=='partial_evidence_validated'
    assert [r['status'] for r in result['validation_records']]==['algorithm_error','not_run_after_failure']
    assert (tmp_path/'failed/initial/COMPLETE.json').exists()
    with np.load(tmp_path/'failed/partial-training.npz') as data:assert data['batch_rows'].tolist()==[4]


@pytest.mark.parametrize('damage',['test_split','overlap','reserved_seed'])
def test_invalid_trial_rejected_before_output(tmp_path,damage):
    config,train,val=fixture();seed=73
    if damage=='test_split':val.split='test'
    elif damage=='overlap':val.row_indices=train.row_indices
    else:seed=100
    with pytest.raises(ValueError):
        trial.run_trial(train,val,dataset_name='credit',scheme='preference_conditioned',seed=seed,learning_rate=.001,
                        config=config,folder=tmp_path/'bad',phase='calibration',protocol_digest='test-only')
    assert not (tmp_path/'bad').exists()


@pytest.mark.parametrize('failure_point',['before_first','second_model','second_epoch','validation'])
def test_failed_bank_training_accounting_at_different_boundaries(tmp_path,monkeypatch,failure_point):
    config,train,val=fixture();original=trial.train_epoch
    scheme='independent_fixed_preference_bank';folder=tmp_path/'failed-bank';steps=0
    target={'second_model':3,'second_epoch':23}.get(failure_point)
    def injected(*args,**kwargs):
        if failure_point=='before_first':raise RuntimeError('before first update')
        recorder=kwargs['on_batch']
        def callback(batch):
            nonlocal steps
            recorder(batch);steps+=1
            if steps==target:raise RuntimeError('after completed update')
        kwargs['on_batch']=callback
        return original(*args,**kwargs)
    monkeypatch.setattr(trial,'train_epoch',injected)
    if failure_point=='validation':
        def fail_validation(*args,**kwargs):raise RuntimeError('before validation')
        monkeypatch.setattr(trial,'evaluate_validation',fail_validation)
    result=trial.run_trial(train,val,dataset_name='credit',scheme=scheme,seed=73,learning_rate=.001,
                           config=config,folder=folder,phase='calibration',protocol_digest='test-only')
    expected={'before_first':0,'second_model':3,'second_epoch':23,'validation':22}[failure_point]
    assert result['completed_optimizer_updates']==expected
    assert audit_training(folder,train,config,scheme)['completed_optimizer_updates']==expected
    assert audit_all(folder,train,val,config,scheme)['status']=='partial_evidence_validated'
    # Even a syntactically valid terminal summary cannot invent an extra update.
    result['completed_optimizer_updates']+=1
    (folder/'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError,match='completed_optimizer_updates mismatch'):
        audit_training(folder,train,config,scheme)


@pytest.mark.parametrize('damage',['missing_file','extra_file','hash','record','validation_count','run_id','parameters','metrics_rehashed'])
def test_unified_trial_audit_rejects_tampering(tmp_path,damage):
    import hashlib
    config,train,val=fixture();config['max_development_epochs']=1;folder=tmp_path/'trial'
    result=trial.run_trial(train,val,dataset_name='credit',scheme='preference_conditioned',seed=73,learning_rate=.001,
                           config=config,folder=folder,phase='calibration',protocol_digest='test-only')
    if damage=='missing_file':(folder/'epoch-001/train-00.npz').unlink()
    elif damage=='extra_file':(folder/'unexpected.txt').write_text('extra')
    elif damage=='hash':result['artifacts']['started.json']='0'*64
    elif damage=='record':
        result['validation_records'][0]['selection_hv']+=.1
        path=folder/'epoch-001/record.json';path.write_text(json.dumps(result['validation_records'][0]))
        result['artifacts']['epoch-001/record.json']=hashlib.sha256(path.read_bytes()).hexdigest()
    elif damage=='validation_count':result['validation_forward_examples']+=1
    elif damage=='run_id':result['run_id']='wrong'
    elif damage=='parameters':result['trainable_parameters']+=1
    else:
        path=folder/'epoch-001/validation-metrics.json';metrics=json.loads(path.read_text());metrics['mean_bce']+=.1
        path.write_text(json.dumps(metrics))
        result['artifacts']['epoch-001/validation-metrics.json']=hashlib.sha256(path.read_bytes()).hexdigest()
    (folder/'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError):audit_all(folder,train,val,config)


@pytest.mark.parametrize('damage',['adam_moment','objectives'])
def test_replay_rejects_coherently_modified_training_evidence(tmp_path,damage):
    import hashlib
    config,train,val=fixture();config['max_development_epochs']=1;folder=tmp_path/'trial'
    trial.run_trial(train,val,dataset_name='credit',scheme='preference_conditioned',seed=73,learning_rate=.001,
                    config=config,folder=folder,phase='calibration',protocol_digest='test-only')
    expected=dict(epoch_completed=1,seed=73,batch_size=4,scheme='preference_conditioned',
                  preferences=[[p,1-p] for p in config['preference_first_coordinates']],learning_rate=.001)
    if damage=='adam_moment':
        checkpoint=folder/'epoch-001/checkpoint';path=checkpoint/'model-00.pt'
        state=torch.load(path,weights_only=True)
        next(iter(state['optimizer']['state'].values()))['exp_avg'].add_(.01)
        torch.save(state,path)
        metadata=json.loads((checkpoint/'metadata.json').read_text())
        metadata['models'][0]['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        raw=json.dumps(metadata).encode();(checkpoint/'metadata.json').write_bytes(raw)
        (checkpoint/'COMPLETE.json').write_text(json.dumps(dict(status='complete',metadata_sha256=hashlib.sha256(raw).hexdigest())))
    else:
        path=folder/'epoch-001/train-00.npz'
        with np.load(path) as data:arrays={k:data[k] for k in data.files}
        arrays['objectives'][0,:]+=1
        arrays['scalar_losses'][0]=np.max(arrays['objectives'][0]/arrays['preferences'][0])
        np.savez_compressed(path,**arrays)
    with pytest.raises(ValueError,match='Adam|Replayed objective'):
        audit_epoch_trajectory(folder,train=train,validation=val,expected_protocol_digest='test-only',expected_training=expected)
