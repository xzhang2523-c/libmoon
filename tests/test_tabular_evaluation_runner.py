import copy

import numpy as np
import pytest

from pathlib import Path
import runpy

fixture = runpy.run_path(str(Path(__file__).with_name('test_tabular_final_training.py')))['fixture']
from scripts.benchmark_vlmop1 import write_json
from scripts.prepare_formal_evaluation import digest
from scripts.tabular_checkpoint import dataset_identity
import scripts.run_tabular_evaluation as runner


def test_frozen_gpu_policy_controls_check_and_unknown_rejected(tmp_path,monkeypatch):
    called=[]
    monkeypatch.setattr(runner,'check_gpu',lambda output:called.append('exclusive'))
    monkeypatch.setattr(runner,'observe_shared_gpu',lambda output:called.append('shared'))
    runner.check_execution_gpu(tmp_path,{})
    runner.check_execution_gpu(tmp_path,{'gpu_execution_policy':'shared_gpu_quality_only'})
    assert called==['exclusive','shared']
    with pytest.raises(ValueError,match='Unknown frozen'):
        runner.check_execution_gpu(tmp_path,{'gpu_execution_policy':'unknown'})


def test_shared_fixture_flag_cannot_claim_cpu_as_cuda(tmp_path):
    from scripts.check_tabular_final_devices import check
    with pytest.raises(ValueError,match='requires CUDA'):
        check(tmp_path/'absent','cpu',allow_shared_gpu=True)
    assert not (tmp_path/'absent').exists()


def test_missing_cuda_evidence_blocks_freeze_without_output(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'configure_cuda',lambda:None)
    with pytest.raises(FileNotFoundError):
        runner.freeze(tmp_path/'forbidden',tmp_path/'plan.json',cuda_check=tmp_path/'missing')
    assert not (tmp_path/'forbidden').exists()


def test_cpu_fixture_cannot_satisfy_cuda_gate(tmp_path):
    write_json(tmp_path/'summary.json',dict(status='passed',device='cpu',cases=[]))
    write_json(tmp_path/'manifest-sha256.json',{'summary.json':runner.sha(tmp_path/'summary.json')})
    with pytest.raises(ValueError,match='actual CUDA'):
        runner.verify_cuda_evidence(tmp_path)


def test_five_seed_real_cpu_fixture_grid_and_idempotent_restart(
    tmp_path, monkeypatch, retained_evidence_space
):
    plan,_,train,val=fixture('preference_conditioned')
    test=copy.copy(val);test.split='test';test.row_indices=np.arange(8)+200
    protocol=dict(plan=plan,storage_estimate_bytes=0,
                  data_preflight={'datasets':{'credit':{'splits':{'test':{'identity':dataset_identity(test)}}}}})
    monkeypatch.setattr(runner,'configure_cuda',lambda:None)
    monkeypatch.setattr(runner,'validate',lambda output:protocol)
    monkeypatch.setattr(runner,'check_gpu',lambda output:None)
    monkeypatch.setattr(runner,'load_data',lambda p,n:(train,val))
    monkeypatch.setattr(runner,'test_loader',lambda p,n:test)
    retained_evidence_space(tmp_path, free_bytes=4_999_999_999)
    with pytest.raises(RuntimeError, match='Insufficient final evidence storage headroom'):
        runner.run(tmp_path)
    assert not (tmp_path / 'ACTIVE_RUN.json').exists()

    retained_evidence_space(tmp_path)
    runner.run(tmp_path)
    finished=runner.read(tmp_path/'completion.json')
    assert finished['recorded']==5 and finished['statuses']=={'completed':5}
    assert len(finished['result_sha256'])==5
    def forbidden(*args):raise AssertionError('Final results should be reused without loading test again')
    monkeypatch.setattr(runner,'test_loader',forbidden)
    runner.run(tmp_path)
    assert runner.read(tmp_path/'completion.json')==finished


def test_development_failed_jobs_preserved_and_no_data_access(
    tmp_path, monkeypatch, retained_evidence_space
):
    plan,_,_,_=fixture('preference_conditioned')
    for job in plan['jobs']:job.update(status='development_failed',epochs=None,learning_rate=None)
    plan['preparation_digest']=digest({k:v for k,v in plan.items() if k!='preparation_digest'})
    protocol=dict(plan=plan,storage_estimate_bytes=0)
    monkeypatch.setattr(runner,'configure_cuda',lambda:None)
    monkeypatch.setattr(runner,'validate',lambda output:protocol)
    monkeypatch.setattr(runner,'check_gpu',lambda output:None)
    def forbidden(*args):raise AssertionError('Blocked jobs must not load data')
    monkeypatch.setattr(runner,'load_data',forbidden)
    retained_evidence_space(tmp_path)
    runner.run(tmp_path)
    assert runner.read(tmp_path/'completion.json')['statuses']=={'development_failed':5}
    assert len(list((tmp_path/'runs').glob('*/result.json')))==5


def test_frozen_source_change_rejected(tmp_path,monkeypatch):
    source=tmp_path/'source.py';source.write_text('original')
    protocol=dict(runtime={'fixture':True},source_sha256={'source.py':runner.sha(source)},plan={'fixture':True})
    protocol['plan']['preparation_digest']=digest(protocol['plan'])
    write_json(tmp_path/'protocol.json',protocol);(tmp_path/'source.zip').write_bytes(b'fixture')
    write_json(tmp_path/'freeze.json',dict(protocol_sha256=runner.sha(tmp_path/'protocol.json'),source_zip_sha256=runner.sha(tmp_path/'source.zip')))
    monkeypatch.setattr(runner,'ROOT',tmp_path);monkeypatch.setattr(runner,'runtime',lambda:{'fixture':True})
    assert runner.validate(tmp_path)==protocol
    source.write_text('changed')
    with pytest.raises(ValueError,match='Frozen file mismatch'):runner.validate(tmp_path)
