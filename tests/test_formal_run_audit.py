"""Tampered records must fail even after their artifact hashes are updated."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.formal_run_worker import execute_run
from scripts.audit_formal_run import audit_run


@pytest.fixture
def run(tmp_path):
    root=Path(__file__).resolve().parents[1]
    config=json.loads((root/'docs/evaluation_protocol.json').read_text())['synthetic']
    task=config['evaluation_tasks'][-1]
    config.update(device='cpu',particles=4,updates=3,front_samples=101)
    config['nsga2'].update(population=4,offspring=4)
    folder=tmp_path/'run'
    record=execute_run(task,'ls',73,.001,config,folder,phase='calibration',protocol_digest='test-only')
    assert record['status']=='completed'
    identity={k:record[k] for k in ['phase','task','method','seed','learning_rate','protocol_digest']}
    return task,config,folder,record,identity


@pytest.mark.parametrize('change',['flags','objectives','preferences','metric','cost','identity','missing_hash'])
def test_rewritten_hashes_do_not_hide_corruption(run,change):
    task,config,folder,record,identity=run
    if change in {'flags','objectives','preferences'}:
        path=folder/'arrays.npz'
        with np.load(path) as data:arrays={k:data[k] for k in data.files}
        if change=='flags':arrays['batch_requires_grad'][0]=False
        elif change=='objectives':arrays['evaluated_y'][0,0]+=.1
        else:arrays['preferences']=arrays['preferences'][::-1]
        np.savez_compressed(path,**arrays)
        record['artifacts']['arrays.npz']=hashlib.sha256(path.read_bytes()).hexdigest()
    elif change=='metric':record['metrics']['hv']+=.1
    elif change=='cost':record['counts']['solver_requests']+=1
    elif change=='identity':record['seed']=100
    else:del record['artifacts']['arrays.npz']
    (folder/'result.json').write_text(json.dumps(record))
    with pytest.raises((AssertionError,ValueError)):
        audit_run(folder,task,config,identity)
