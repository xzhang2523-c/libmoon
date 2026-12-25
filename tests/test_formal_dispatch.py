"""Scheduling/locking tests with fake workers; no evaluation seeds are optimized."""
import json
from pathlib import Path
import pytest

import scripts.run_formal_evaluation as dispatcher


def fixture(monkeypatch):
    task=dict(id='test-task',name='ZDT1',n_var=2,n_obj=2,hv_ref=[1.1,1.1])
    jobs=[dict(job_id=str(i),task='test-task',method='ls',seed=100+i,learning_rate=.001,
               status='planned_not_executed') for i in range(2)]
    protocol=dict(source_sha256={},plan=dict(synthetic=dict(evaluation_tasks=[task]),jobs=jobs))
    calls=[]
    def worker(task,method,seed,rate,config,folder,**kwargs):
        calls.append(seed)
        folder.mkdir(parents=True)
        (folder/'result.json').write_text(json.dumps(dict(status='algorithm_error' if seed==101 else 'completed')))
    def auditor(folder,*args):
        record=json.loads((folder/'result.json').read_text())
        return dict(status=record['status'],completed=record['status']=='completed',objective_rows_recomputed=4)
    monkeypatch.setattr(dispatcher,'execute_run',worker)
    monkeypatch.setattr(dispatcher,'audit_run',auditor)
    return protocol,calls


def test_terminal_success_and_failure_are_not_retried(tmp_path,monkeypatch):
    protocol,calls=fixture(monkeypatch)
    first=dispatcher.process_grid(protocol,tmp_path,execute=True)
    second=dispatcher.process_grid(protocol,tmp_path,execute=True)
    assert calls==[100,101]
    assert first==second
    assert first['full_grid_complete'] and first['completed']==1 and first['failures']==1


def test_incomplete_attempt_refuses_automatic_retry(tmp_path,monkeypatch):
    protocol,calls=fixture(monkeypatch)
    (tmp_path/'runs/0').mkdir(parents=True)
    (tmp_path/'runs/0/started.json').write_text('{}')
    with pytest.raises(RuntimeError,match='refusing retry'):
        dispatcher.process_grid(protocol,tmp_path,execute=True)
    assert not calls


def test_partial_audit_does_not_execute_missing_jobs(tmp_path,monkeypatch):
    protocol,calls=fixture(monkeypatch)
    report=dispatcher.process_grid(protocol,tmp_path)
    assert report['missing']==2 and not report['full_grid_complete'] and not calls


def test_unexpected_run_refused(tmp_path,monkeypatch):
    protocol,calls=fixture(monkeypatch)
    (tmp_path/'runs/unexpected').mkdir(parents=True)
    with pytest.raises(ValueError,match='Unexpected'):
        dispatcher.process_grid(protocol,tmp_path,execute=True)
    assert not calls


def test_audit_failure_stops_scheduling(tmp_path,monkeypatch):
    protocol,calls=fixture(monkeypatch)
    def reject(*args):raise ValueError('corrupt saved evidence')
    monkeypatch.setattr(dispatcher,'audit_run',reject)
    with pytest.raises(ValueError,match='corrupt'):
        dispatcher.process_grid(protocol,tmp_path,execute=True)
    assert calls==[100]


def test_os_lock_rejects_concurrent_owner_and_releases(tmp_path):
    with dispatcher.execution_lock(tmp_path):
        with pytest.raises(OSError):
            with dispatcher.execution_lock(tmp_path):pass
    with dispatcher.execution_lock(tmp_path):pass


def test_hash_verifier_rejects_changed_or_outside_files(tmp_path):
    path=tmp_path/'code.py'
    path.write_text('original')
    expected={'code.py':dispatcher.sha(path)}
    dispatcher.verify_hashes(tmp_path,expected)
    path.write_text('changed')
    with pytest.raises(ValueError):dispatcher.verify_hashes(tmp_path,expected)
    with pytest.raises(ValueError):dispatcher.verify_hashes(tmp_path,{'../outside.py':'invalid'})
