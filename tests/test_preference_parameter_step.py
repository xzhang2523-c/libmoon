"""Finite updater counterexamples, rollback, and full-state NN continuation."""
import copy
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from libmoon.model.preference_update import pmgda_parameter_step
from libmoon.model.multimnist_preference import MultiMNISTPreferenceTrainer, TIMING_FIELDS
from libmoon.problem.mtl.loaders.multimnist_preference_data import MultiMNISTRows


def setup_scalar():
    model=torch.nn.Linear(1,1,bias=False).double()
    with torch.no_grad(): model.weight.fill_(1.5)
    def evaluate():
        x=model.weight.reshape(())
        return torch.stack([(x-1)**2+.1,(x+1)**2+.1])
    losses=evaluate()
    jac=torch.stack([torch.autograd.grad(v,model.weight,retain_graph=True)[0].reshape(-1) for v in losses])
    model.weight.grad=torch.ones_like(model.weight)
    return model,evaluate,losses,jac


def test_curved_correction_rejects_large_raw_step_and_accepts_actual_decrease():
    model,evaluate,losses,jac=setup_scalar()
    result=pmgda_parameter_step(model,jac,losses,[.5,.5],evaluate,learning_rate=10.,h_tol=.01)
    assert result['backtracks']>0
    assert result['same_batch_h_after']<result['same_batch_h_before']
    assert result['actual_h_directional_product']<0
    assert result['actual_parameter_delta_norm']>0


def test_rejected_search_restores_parameters_and_does_not_hide_failure():
    model,evaluate,losses,jac=setup_scalar();before=model.weight.detach().clone()
    with pytest.raises(FloatingPointError,match='parameters restored'):
        pmgda_parameter_step(model,jac,losses,[.5,.5],evaluate,learning_rate=10.,h_tol=.01,max_backtracks=0)
    assert torch.equal(model.weight,before)


def same(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert type(a)==type(b) and len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b


def numerical(state):
    state=copy.deepcopy(state)
    for event in state['history']:
        for key in TIMING_FIELDS:event.pop(key)
    return state


def test_directional_nn_full_state_continuation_and_explicit_legacy_identity(tmp_path):
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    # PyTorch 2.2 does not expose this optional backend-control module.
    # The continuation/state assertions below still execute on that profile.
    if hasattr(torch.backends, 'nnpack'):
        torch.backends.nnpack.set_flags(False)
    rng=np.random.default_rng(321)
    rows=MultiMNISTRows(rng.integers(0,256,(4,1,36,36),dtype=np.uint8),rng.integers(0,10,(4,2),dtype=np.int64))
    opts=dict(ray=[.5,.5],batch_size=4,step_policy='directional_backtracking')
    t=MultiMNISTPreferenceTrainer('pmgda',0,**opts)
    t.train_epoch(rows);t.save_checkpoint(tmp_path/'epoch1.pt')
    t.train_epoch(rows);expected=numerical(t.state_dict())
    restored=MultiMNISTPreferenceTrainer('pmgda',0,**opts)
    restored.load_checkpoint(tmp_path/'epoch1.pt');restored.train_epoch(rows)
    same(expected,numerical(restored.state_dict()))
    assert all(event['accepted'] and event['actual_parameter_delta_norm']>0 for event in restored.history)
    assert restored._config()['optimizer']=='SGD'
    legacy=MultiMNISTPreferenceTrainer('pmgda',0,ray=[.5,.5],batch_size=4)
    assert legacy._config()['optimizer']=='Adam' and legacy.method=='pmgda_full_parameter'
    with pytest.raises(ValueError,match='configuration mismatch'):
        legacy.load_checkpoint(tmp_path/'epoch1.pt')


def test_cli_retains_directional_policy_and_backend_across_fresh_processes(tmp_path):
    rng=np.random.default_rng(321)
    data=tmp_path/'data.npz'
    np.savez(data,trainX=rng.integers(0,256,(6,1,36,36),dtype=np.uint8),
             trainLabel=rng.integers(0,10,(6,2),dtype=np.int64))
    train,validation=tmp_path/'train.npy',tmp_path/'validation.npy'
    np.save(train,np.array([0,1]));np.save(validation,np.array([2,3]))
    script=Path(__file__).resolve().parents[1]/'examples/multimnist_preference.py'
    common=[sys.executable,'-B',str(script),'--data-root',str(data),'--device','cpu',
            '--train-indices',str(train),'--validation-indices',str(validation)]
    environment=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='-1')
    subprocess.run([*common,'--method','pmgda','--ray','.5','.5','--pmgda-step-policy','directional_backtracking',
        '--cudnn','--seed','0','--batch-size','2','--epochs','2','--stop-after','1',
        '--output',str(tmp_path/'prefix')],env=environment,check=True,capture_output=True,text=True)
    saved=tmp_path/'prefix/epoch-001.pt'
    subprocess.run([*common,'--resume',str(saved),'--output',str(tmp_path/'continued')],
                   env=environment,check=True,capture_output=True,text=True)
    state=torch.load(tmp_path/'continued/epoch-002.pt',weights_only=True)
    assert state['config']['step_policy']=='pmgda_same_batch_directional_backtracking.v1'
    assert state['runtime']['cudnn_enabled'] is True and state['global_updates']==2
    rejected=subprocess.run([*common,'--resume',str(saved),'--no-cudnn','--output',str(tmp_path/'wrong')],
                            env=environment,capture_output=True,text=True)
    assert rejected.returncode==2 and 'retains the saved cuDNN backend' in rejected.stderr
