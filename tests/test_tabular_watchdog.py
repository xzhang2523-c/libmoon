import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(os.name!='nt',reason='Windows process handles and power API')

from scripts.tabular_watchdog import decision, identity, supervise, write
from scripts.status_json import read_json


def child(output, state=None, seconds=.7):
    code='import os,time,json,pathlib; time.sleep('+str(seconds)+'); '
    if state:
        code+='pathlib.Path('+repr(str(output/'ACTIVE_RUN.json'))+').write_text(json.dumps({"pid":os.getpid(),"status":'+repr(state)+'}))'
    return subprocess.Popen([sys._base_executable,'-c',code],creationflags=subprocess.CREATE_NO_WINDOW)


def test_unexpected_exit_restarts_once_then_completion_stops(tmp_path):
    output=tmp_path/'grid';(output/'runs').mkdir(parents=True)
    folder=tmp_path/'watch'; first=child(output); launched=[]
    def launch(attempt,reason):
        assert 'unknown' in reason
        replacement=child(output,'completed');launched.append(replacement)
        return identity(replacement.pid)
    supervise(output,folder,identity(first.pid),launch=launch,delay=.01,poll=.01)
    assert len(launched)==1
    assert json.loads((folder/'status.json').read_text())['status']=='completed'
    assert len(json.loads((folder/'journal.json').read_text())['attempts'])==1
    first.wait();launched[0].wait()


@pytest.mark.parametrize('scenario',['error','complete','disabled'])
def test_no_retry_for_recorded_error_completion_or_explicit_stop(tmp_path,scenario):
    output=tmp_path/'grid';(output/'runs').mkdir(parents=True);folder=tmp_path/'watch'
    initial=child(output,'completed' if scenario=='complete' else None)
    worker=identity(initial.pid)
    if scenario=='error':
        write(output/'STOPPED.json',dict(pid=initial.pid,error='audit checksum mismatch'))
        # This test exercises the no-retry policy for a current error, not
        # agreement between Windows process and filesystem timestamp clocks.
        created=(worker['creation']-116444736000000000)/10_000_000
        os.utime(output/'STOPPED.json',(created+1,created+1))
    elif scenario=='disabled':
        folder.mkdir();(folder/'DISABLE_AUTO_RESTART').touch()
    def forbidden(*args):
        pytest.fail('Must not launch another worker')
    supervise(output,folder,worker,launch=forbidden,delay=.01,poll=.01)
    expected={'error':'recorded_failure','complete':'completed','disabled':'disabled_by_stop_file'}[scenario]
    assert json.loads((folder/'status.json').read_text())['status']==expected
    initial.wait()


@pytest.mark.parametrize('offset,pid,expected', [
    (-1, 123, 'unexpected_exit'),
    (0, 123, 'recorded_failure'),
    (1, 123, 'recorded_failure'),
    (1, 456, 'unexpected_exit'),
])
def test_recorded_error_requires_current_timestamp_and_matching_pid(tmp_path, offset, pid, expected):
    (tmp_path/'runs').mkdir()
    created=1700000000
    worker=dict(pid=123,creation=116444736000000000+created*10_000_000)
    stopped=tmp_path/'STOPPED.json'
    write(stopped,dict(pid=pid,error='fixture'))
    os.utime(stopped,(created+offset,created+offset))
    assert decision(tmp_path,worker)==expected


def test_restart_limit_is_persistent_and_bounded(tmp_path):
    output=tmp_path/'grid';(output/'runs').mkdir(parents=True);folder=tmp_path/'watch'
    processes=[child(output)]
    def launch(*args):
        processes.append(child(output));return identity(processes[-1].pid)
    supervise(output,folder,identity(processes[0].pid),launch=launch,max_restarts=2,delay=.01,poll=.01)
    assert len(processes)==3
    status=json.loads((folder/'status.json').read_text())
    assert status['status']=='restart_limit_reached' and status['restarts_used']==2
    for process in processes:process.wait()


def test_replacement_bootstrap_attaches_awake_and_releases_on_exit(tmp_path):
    # Real bootstrap and native awake subprocess; fixture replaces only the costly
    # formal grid with a short callable. No running experiment is terminated.
    output=tmp_path/'grid';output.mkdir();attempt=tmp_path/'restart';attempt.mkdir()
    root=Path(__file__).resolve().parents[1]
    code='\n'.join([
        'import time',
        'from pathlib import Path',
        'from scripts import run_tabular_development_resumable as entry',
        'from scripts.tabular_watchdog import worker_main',
        'entry.main=lambda:time.sleep(1)',
        f'worker_main(Path({str(output)!r}),Path({str(attempt)!r}),"fixture")',
    ])
    done=subprocess.run([sys.executable,'-c',code],cwd=root,capture_output=True,text=True,timeout=45)
    assert done.returncode==0,done.stderr
    import time
    for _ in range(50):
        awake=read_json(attempt/'awake.json')
        if awake['status']=='released_target_exited':break
        time.sleep(.1)
    assert awake['status']=='released_target_exited'
    assert awake['held_request_types']==[] and not awake['display_required']
    worker=json.loads((attempt/'worker.json').read_text())
    assert awake['target_pid']==worker['pid']
    assert awake['target_creation_filetime']==worker['creation']
