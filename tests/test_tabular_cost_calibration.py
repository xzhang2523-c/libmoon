import pytest

import scripts.calibrate_tabular_costs as calibration


def test_only_packaged_codex_desktop_exempted(monkeypatch):
    desktop=r'C:\Program Files\WindowsApps\OpenAI.Codex_26.924.1866.0_x64__2p2nqsd0c76g0\app\ChatGPT.exe'
    assert calibration.is_codex_desktop(desktop)
    for other in [r'C:\temp\ChatGPT.exe',r'C:\Python\python.exe',desktop.replace('OpenAI.Codex_','Other_')]:
        assert not calibration.is_codex_desktop(other)
    class Result:
        stdout=f'41236, {desktop}\n123, C:\\Python\\python.exe\n'
    monkeypatch.setattr(calibration.subprocess,'run',lambda *a,**k:Result())
    observations=[]
    assert calibration.cuda_processes(observations)==[123]
    assert len(observations[0]['processes'])==2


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
