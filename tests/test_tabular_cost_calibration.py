import pytest

import scripts.calibrate_tabular_costs as calibration


def test_gpu_process_reports_have_no_paths_or_pids(monkeypatch):
    class Result:
        stdout = '123\n456\n123\n'

    def query(command, **kwargs):
        assert '--query-compute-apps=pid' in command
        return Result()

    monkeypatch.setattr(calibration.subprocess, 'run', query)
    observations = []
    assert calibration.cuda_processes(observations) == [123, 456]
    assert set(observations[0]) == {'time_unix', 'process_count'}
    assert observations[0]['process_count'] == 2
    Result.stdout = 'unknown\n'
    with pytest.raises(RuntimeError, match='Unrecognized'):
        calibration.cuda_processes()


@pytest.mark.parametrize('fail',[False,True])
def test_timer_synchronizes_and_preserves_return_or_exception(monkeypatch,fail):
    events=[];records=[];ticks=iter([10.,12.5])
    monkeypatch.setattr(calibration.time,'perf_counter',lambda:next(ticks))
    def function(value):
        events.append('work')
        if fail:raise RuntimeError('original failure')
        return value
    wrapped=calibration.timed_call(function,'training',records,lambda:events.append('sync'))
    sentinel=object()
    if fail:
        with pytest.raises(RuntimeError,match='original failure'):wrapped(sentinel)
    else:assert wrapped(sentinel) is sentinel
    assert events==['sync','work','sync']
    assert records==[dict(operation='training',status='failed' if fail else 'completed',seconds=2.5)]


def test_storage_counts_bytes_without_double_counting(tmp_path):
    for name,size in [('initial/model.pt',10),('epoch-001/checkpoint/model.pt',20),
                      ('epoch-001/validation.npz',5),('epoch-002/train-00.npz',7),('result.json',3)]:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'x'*size)
    assert calibration.storage(tmp_path)==dict(total_bytes=45,file_count=5,initial_checkpoint_bytes=10,
                                               epoch_bytes={'epoch-001':25,'epoch-002':7})


def test_short_budget_rejected_before_creating_output(tmp_path):
    with pytest.raises(ValueError,match='two full epochs'):
        calibration.calibrate(tmp_path/'invalid',epochs=1)
    assert not (tmp_path/'invalid').exists()
