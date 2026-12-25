import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.run_tabular_development as runner


def config():
    return json.loads((Path(__file__).resolve().parents[1] / 'docs/evaluation_protocol.json').read_text())['tabular']


def test_grid_full_budget_and_seed_boundary():
    cfg = config(); jobs = runner.grid(cfg)
    assert len(jobs) == len({j['job_id'] for j in jobs}) == 24
    assert sum(11 if j['scheme']=='independent_fixed_preference_bank' else 1 for j in jobs)==144
    cfg['development_seeds'].append(100)
    with pytest.raises(ValueError, match='overlap'):
        runner.grid(cfg)


def test_external_recovery_preserves_bytes_and_refuses_terminal(tmp_path, monkeypatch):
    job = runner.grid(config())[0]; job_id = job['job_id']
    monkeypatch.setattr(runner, 'validate', lambda output: {'jobs':[job]})
    folder = tmp_path / 'runs' / job_id; folder.mkdir(parents=True)
    (folder / 'started.json').write_text('{"original":true}')
    original = (folder / 'started.json').read_bytes()
    with pytest.raises(ValueError, match='nonempty'):
        runner.recover_external(tmp_path, job_id, '')
    runner.recover_external(tmp_path, job_id, 'Fixture process terminated by external desktop restart')
    archive = tmp_path / 'interruptions' / job_id / 'attempt-001'
    assert (archive / 'started.json').read_bytes() == original
    assert not folder.exists()
    assert runner.read(archive / 'external-interruption.json')['missing_interrupted_work']=='unknown'
    folder.mkdir(); (folder/'result.json').write_text('{}')
    with pytest.raises(ValueError, match='Terminal'):
        runner.recover_external(tmp_path, job_id, 'must not retry terminal')


def test_full_dispatch_audit_selection_resume_and_tamper(tmp_path, monkeypatch, retained_evidence_space):
    torch.set_num_threads(1)
    cfg = config()
    cfg.update(device='cpu', batch_size=4, max_development_epochs=2,
               datasets=[{'id':'credit'}], learning_rates=[.001],
               schemes=['preference_conditioned'])
    protocol = dict(config=cfg, jobs=runner.grid(cfg), estimated_storage_bytes=0)
    train = SimpleNamespace(split='train', x=torch.randn(8,3), y=torch.tensor([0,1]*4),
                            s=torch.tensor([0,0,1,1]*2), row_indices=np.arange(8), feature_names=['a','b','c'])
    val = copy.copy(train); val.split='val'; val.row_indices=np.arange(8)+100
    val.x=torch.randn(8,3)
    monkeypatch.setattr(runner, 'configure_cuda', lambda: None)
    monkeypatch.setattr(runner, 'validate', lambda output: protocol)
    monkeypatch.setattr(runner, 'check_gpu', lambda output: None)
    monkeypatch.setattr(runner, 'load_data', lambda p,n: (train,val))
    real_audit = runner.audit_trial
    def cpu_audit(*args, **kwargs):
        kwargs['device']='cpu'
        return real_audit(*args, **kwargs)
    monkeypatch.setattr(runner, 'audit_trial', cpu_audit)
    retained_evidence_space(tmp_path, free_bytes=4_999_999_999)
    with pytest.raises(RuntimeError, match='Insufficient disk headroom'):
        runner.run(tmp_path)
    assert not (tmp_path / 'ACTIVE_RUN.json').exists()

    retained_evidence_space(tmp_path)
    runner.run(tmp_path)
    assert runner.read(tmp_path / 'ACTIVE_RUN.json')['completed_and_audited']==2
    selected = runner.read(tmp_path/'selection.json')
    assert selected['selections'][0]['status']=='selected' and selected['test_access'] is False
    hashes = {p: runner.sha(p) for p in (tmp_path/'runs').rglob('*') if p.is_file()}
    def forbidden(*args, **kwargs):
        raise AssertionError('Completed trial must not be rerun or replayed again with intact receipt')
    monkeypatch.setattr(runner, 'run_trial', forbidden)
    monkeypatch.setattr(runner, 'audit_trial', forbidden)
    runner.run(tmp_path)
    assert all(runner.sha(p)==h for p,h in hashes.items())
    damaged = next((tmp_path/'runs').glob('*/epoch-001/train-00.npz'))
    damaged.write_bytes(damaged.read_bytes()+b'tamper')
    with pytest.raises(ValueError, match='Frozen file mismatch'):
        runner.run(tmp_path)


def test_interrupted_directory_never_silently_retried(tmp_path, monkeypatch, retained_evidence_space):
    cfg=config(); cfg.update(datasets=[{'id':'credit'}], schemes=['preference_conditioned'], learning_rates=[.001])
    p=dict(config=cfg,jobs=runner.grid(cfg),estimated_storage_bytes=0)
    folder=tmp_path/'runs'/p['jobs'][0]['job_id'];folder.mkdir(parents=True)
    monkeypatch.setattr(runner,'configure_cuda',lambda:None)
    monkeypatch.setattr(runner,'validate',lambda output:p)
    monkeypatch.setattr(runner,'check_gpu',lambda output:None)
    monkeypatch.setattr(runner,'load_data',lambda p,n:(None,None))
    retained_evidence_space(tmp_path)
    with pytest.raises(RuntimeError,match='Interrupted trial'):
        runner.run(tmp_path)
