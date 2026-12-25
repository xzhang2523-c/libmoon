import copy
import numpy as np
import pytest

from pathlib import Path
import runpy

fixture = runpy.run_path(str(Path(__file__).with_name('test_tabular_final_training.py')))['fixture']
from scripts.benchmark_vlmop1 import write_json
from scripts.tabular_checkpoint import dataset_identity
import scripts.run_tabular_evaluation as runner
import scripts.report_tabular_evaluation as reporting


def test_complete_cpu_fixture_grid_to_independent_report_then_tamper(
    tmp_path, monkeypatch, retained_evidence_space
):
    plan,_,train,val=fixture('preference_conditioned')
    test=copy.copy(val);test.split='test';test.row_indices=np.arange(8)+200
    protocol=dict(plan=plan,source_sha256={},storage_estimate_bytes=0,
                  data_preflight={'datasets':{'credit':{'splits':{'test':{'identity':dataset_identity(test)}}}}})
    evaluation=tmp_path/'evaluation';evaluation.mkdir()
    write_json(evaluation/'protocol.json',protocol);(evaluation/'source.zip').write_bytes(b'fixture')
    write_json(evaluation/'freeze.json',dict(protocol_sha256=runner.sha(evaluation/'protocol.json'),source_zip_sha256=runner.sha(evaluation/'source.zip')))
    monkeypatch.setattr(runner,'configure_cuda',lambda:None)
    monkeypatch.setattr(runner,'validate',lambda output:protocol)
    monkeypatch.setattr(runner,'check_gpu',lambda output:None)
    monkeypatch.setattr(runner,'load_data',lambda p,n:(train,val))
    monkeypatch.setattr(runner,'test_loader',lambda p,n:test)
    retained_evidence_space(evaluation)
    runner.run(evaluation)
    monkeypatch.setattr(reporting,'load_data',lambda p,n:(train,val))
    monkeypatch.setattr(reporting,'test_loader',lambda p,n:test)
    result=reporting.report(evaluation,tmp_path/'report')
    assert result['recorded']==result['planned']==5
    assert result['groups'][0]['quality']['test_hv']['n']==5 and len(result['cpu_replays'])==5
    assert (tmp_path/'report/README.md').exists()
    costs=runner.read(tmp_path/'report/costs.json')
    assert costs['final']['groups'][0]['completed_trials']==5
    assert costs['final']['groups'][0]['initialized_models']==5
    assert costs['final']['groups'][0]['completed_optimizer_updates']>0
    assert costs['final']['total_project_compute'] is None
    first=evaluation/'runs'/plan['jobs'][0]['job_id']/'test/test.npz'
    first.write_bytes(first.read_bytes()+b'modified')
    with pytest.raises(ValueError,match='evidence changed'):
        reporting.report(evaluation,tmp_path/'must-not-exist')
    assert not (tmp_path/'must-not-exist').exists()
