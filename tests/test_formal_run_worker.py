"""Real short algorithm runs and forced failure preservation, not final evaluation."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import pymoo

from scripts.formal_run_worker import execute_run
from scripts.audit_cost_events import verify_costs
from scripts.audit_formal_run import audit_run


def settings():
    root=Path(__file__).resolve().parents[1]
    config=json.loads((root/'docs/evaluation_protocol.json').read_text())['synthetic']
    task=config['evaluation_tasks'][-1]
    config.update(device='cpu',particles=4,updates=3,front_samples=101)
    config['nsga2'].update(population=4,offspring=4)
    return task,config


@pytest.mark.parametrize('method,device', [(m,'cpu') for m in ['ls','tche','mgda','epo','pmgda','nsga2']]
                         + [(m,'cuda') for m in ['ls','tche','mgda','epo','pmgda']])
def test_real_six_path_worker_saves_recomputable_flags(method,device,tmp_path):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    if method=='nsga2' and pymoo.__version__!='0.6.2':
        pytest.skip('Formal NSGA-II protocol requires pymoo 0.6.2; rejection tested separately')
    task,config=settings()
    config['device']=device
    folder=tmp_path/method
    dtype=torch.get_default_dtype()
    record=execute_run(task,method,73,None if method=='nsga2' else .001,config,folder,
                       phase='calibration',protocol_digest='test-only')
    assert record['status']=='completed',record
    assert torch.get_default_dtype()==dtype
    assert record['counts']['objective_points']==16
    identity={k:record[k] for k in ['phase','task','method','seed','learning_rate','protocol_digest']}
    assert audit_run(folder,task,config,identity)['objective_rows_recomputed']==16
    with np.load(folder/'arrays.npz') as arrays:
        rows,flags=arrays['batch_rows'],arrays['batch_requires_grad']
        assert flags.dtype==np.bool_ and len(rows)==len(flags)
        assert int(rows[flags].sum())==(0 if method=='nsga2' else 12)
        verify_costs(json.loads((folder/'events.json').read_text()),record['counts'],rows,
                     expected_points=16,gradient_points=int(rows[flags].sum()))
    before=(folder/'result.json').read_bytes()
    with pytest.raises(FileExistsError):
        execute_run(task,method,73,None if method=='nsga2' else .001,config,folder,
                    phase='calibration',protocol_digest='test-only')
    assert (folder/'result.json').read_bytes()==before


def test_failure_preserves_evaluated_prefix_and_restores_patches(tmp_path):
    task,config=settings()
    folder=tmp_path/'failed'
    original=torch.autograd.backward
    def failure(*args,**kwargs):
        raise RuntimeError('deliberate calibration failure')
    with patch('torch.autograd.backward',failure):
        record=execute_run(task,'ls',73,.001,config,folder,phase='calibration',protocol_digest='test-only')
        assert torch.autograd.backward is failure
    assert torch.autograd.backward is original
    assert record['status']=='algorithm_error'
    assert record['counts']['failed_events']==1
    identity={k:record[k] for k in ['phase','task','method','seed','learning_rate','protocol_digest']}
    verified=audit_run(folder,task,config,identity)
    assert not verified['completed'] and verified['objective_rows_recomputed']==4
    assert (folder/'error.log').is_file()
    with np.load(folder/'prefix.npz') as prefix:
        assert prefix['x'].shape==(4,10)
        assert prefix['batch_requires_grad'].tolist()==[True]


@pytest.mark.parametrize('seed',[10,100])
def test_calibration_rejects_reserved_seeds_before_creating_output(seed,tmp_path):
    task,config=settings()
    with pytest.raises(ValueError,match='Calibration'):
        execute_run(task,'ls',seed,.001,config,tmp_path/'forbidden',phase='calibration',protocol_digest='test-only')
    assert not (tmp_path/'forbidden').exists()


def test_worker_rejects_unfrozen_pymoo_version(tmp_path,monkeypatch):
    task,config=settings()
    monkeypatch.setattr(pymoo,'__version__','unfrozen-version')
    with pytest.raises(ValueError,match='NSGA-II configuration'):
        execute_run(task,'nsga2',73,None,config,tmp_path/'wrong-version',phase='calibration',protocol_digest='test-only')
    assert not (tmp_path/'wrong-version').exists()
