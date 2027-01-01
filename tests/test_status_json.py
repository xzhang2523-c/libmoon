"""State-file replacement, bounded sharing conflicts and native handle ownership."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
import subprocess
import sys
import threading

import pytest

from scripts import status_json
from scripts.tabular_watchdog import read as read_watchdog


def sharing_error(code):
    error = (FileNotFoundError(2, 'deterministic replacement window') if code == 2
             else PermissionError(13, 'deterministic sharing conflict'))
    error.winerror = code
    return error


def test_roundtrip_bom_unicode_and_missing_state(tmp_path):
    path = tmp_path/'状态.json'
    document = dict(status='holding_on_ac', target_pid=123, target_creation_filetime=456,
                    held_request_types=[1, 3], display_required=False, reason='状态')
    status_json.write_json(path, document)
    assert status_json.read_json(path) == document
    path.write_text('\ufeff' + json.dumps(document), encoding='utf-8')
    assert read_watchdog(path) == document
    missing = tmp_path/'absent.json'
    assert read_watchdog(missing) == {}
    with pytest.raises(FileNotFoundError):
        status_json.read_json(missing)


def _assert_handle_closed(kernel, handle):
    # A closed HANDLE can produce either ERROR_INVALID_HANDLE or an
    # exception with STATUS_INVALID_HANDLE. Reject every other outcome.
    try:
        valid = kernel.GetHandleInformation(handle, ct.byref(wt.DWORD()))
    except OSError as exc:
        if exc.winerror is None or (exc.winerror & 0xFFFFFFFF) != 0xC0000008:
            raise
    else:
        error = ct.get_last_error()
        assert not valid
        assert error == 6  # ERROR_INVALID_HANDLE


def test_open_snapshot_allows_replacement_and_closes_handle(tmp_path):
    path = tmp_path/'awake.json'
    status_json.write_json(path, {'version': 1})
    kernel = None
    if os.name == 'nt':
        import msvcrt
        kernel = ct.WinDLL('kernel32', use_last_error=True)
        kernel.GetHandleInformation.argtypes = [wt.HANDLE, ct.POINTER(wt.DWORD)]
        kernel.GetHandleInformation.restype = wt.BOOL
    with status_json._shared_reader(path) as stream:
        descriptor = stream.fileno()
        if kernel is not None:
            handle = msvcrt.get_osfhandle(descriptor)
        status_json.write_json(path, {'version': 2})
        assert json.loads(stream.read()) == {'version': 1}
        assert status_json.read_json(path) == {'version': 2}
    assert stream.closed
    if kernel is not None:
        _assert_handle_closed(kernel, handle)
    with pytest.raises(OSError):
        os.fstat(descriptor)
    with status_json._writer_lock(path) as lock:
        if kernel is not None:
            assert kernel.GetHandleInformation(lock, ct.byref(wt.DWORD()))
    if kernel is not None:
        _assert_handle_closed(kernel, lock)
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('code', [2, 5, 32, 33])
def test_read_retries_only_transient_windows_conflicts(tmp_path, monkeypatch, code):
    path = tmp_path/'awake.json'
    status_json.write_json(path, {'target_pid': 123})
    original = status_json._shared_reader
    calls = []
    def open_after_conflict(value):
        calls.append(value)
        if len(calls) < 3:
            raise sharing_error(code)
        return original(value)
    monkeypatch.setattr(status_json, '_shared_reader', open_after_conflict)
    monkeypatch.setattr(status_json.time, 'sleep', lambda _: None)
    assert status_json.read_json(path) == {'target_pid': 123}
    assert len(calls) == 3


@pytest.mark.parametrize('code', [5, 32, 33])
def test_write_retries_without_publishing_partial_json(tmp_path, monkeypatch, code):
    path = tmp_path/'awake.json'
    status_json.write_json(path, {'version': 'old'})
    original = status_json._replace_snapshot
    calls = []
    def replace_after_conflict(source, target):
        calls.append(source)
        assert status_json.read_json(path) == {'version': 'old'}
        if len(calls) < 3:
            raise sharing_error(code)
        return original(source, target)
    monkeypatch.setattr(status_json, '_replace_snapshot', replace_after_conflict)
    monkeypatch.setattr(status_json.time, 'sleep', lambda _: None)
    status_json.write_json(path, {'version': 'new'})
    assert len(calls) == 3 and len(set(calls)) == 1
    assert status_json.read_json(path) == {'version': 'new'}
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('operation', ['read', 'write'])
def test_persistent_access_failure_is_not_swallowed(tmp_path, monkeypatch, operation):
    path = tmp_path/'awake.json'
    status_json.write_json(path, {'version': 'old'})
    calls = []
    def denied(*args):
        calls.append(args)
        raise sharing_error(5)
    monkeypatch.setattr(status_json.time, 'sleep', lambda _: None)
    if operation == 'read':
        monkeypatch.setattr(status_json, '_shared_reader', denied)
        with pytest.raises(PermissionError):
            read_watchdog(path)
    else:
        monkeypatch.setattr(status_json, '_replace_snapshot', denied)
        with pytest.raises(PermissionError):
            status_json.write_json(path, {'version': 'new'})
        assert json.loads(path.read_text()) == {'version': 'old'}
        unpublished = list(tmp_path.glob('*.tmp'))
        assert len(unpublished) == 1
        assert json.loads(unpublished[0].read_text()) == {'version': 'new'}
    assert len(calls) == status_json._SHARING_ATTEMPTS


def test_other_io_errors_and_malformed_json_remain_errors(tmp_path, monkeypatch):
    path = tmp_path/'awake.json'
    path.write_text('{broken', encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):
        read_watchdog(path)
    calls = []
    def denied():
        calls.append(1)
        raise PermissionError(13, 'not a Windows sharing error')
    with pytest.raises(PermissionError):
        status_json._retry_sharing_conflict(denied)
    assert len(calls) == 1


@pytest.mark.parametrize('operation', ['owned_reader', 'write'])
def test_fdopen_failure_closes_owned_descriptor(tmp_path, monkeypatch, operation):
    path = tmp_path/'awake.json'
    status_json.write_json(path, {'target_pid': 123})
    descriptors = []
    def rejected(descriptor, *args, **kwargs):
        descriptors.append(descriptor)
        raise RuntimeError('deliberate fdopen failure')
    monkeypatch.setattr(status_json.os, 'fdopen', rejected)
    with pytest.raises(RuntimeError, match='deliberate fdopen failure'):
        if operation == 'owned_reader':
            # Test descriptor ownership itself on both platforms. The POSIX
            # public reader uses Path.open and never calls os.fdopen.
            descriptor = os.open(path, os.O_RDONLY)
            status_json._owned_file(descriptor, 'rb')
        else:
            status_json.write_json(path, {'target_pid': 456})
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        os.fstat(descriptors[0])
    assert json.loads(path.read_text(encoding='utf-8')) == {'target_pid': 123}


def test_public_read_captures_and_closes_snapshot_under_path_lock(tmp_path, monkeypatch):
    path = tmp_path/'awake.json'
    status_json.write_json(path, {'version': 1})
    original = status_json._shared_reader
    events = []
    @contextmanager
    def locked(value):
        assert value == path
        events.append('lock')
        yield
        events.append('unlock')
    @contextmanager
    def checked_reader(value):
        assert events == ['lock']
        with original(value) as stream:
            events.append('open')
            yield stream
        assert stream.closed
        events.append('close')
    monkeypatch.setattr(status_json, '_writer_lock', locked)
    monkeypatch.setattr(status_json, '_shared_reader', checked_reader)
    assert status_json.read_json(path) == {'version': 1}
    assert events == ['lock', 'open', 'close', 'unlock']


def failed_replace_api(monkeypatch, code, effect=lambda: None):
    # Retain coverage of the legacy contract when extended rename is absent.
    monkeypatch.setattr(status_json, '_windows_rename_snapshot', lambda *args: False)
    class Replace:
        def __call__(self, *args):
            effect()
            return 0
    class Kernel:
        ReplaceFileW = Replace()
    monkeypatch.setattr(status_json.ct, 'WinDLL', lambda *a, **kw: Kernel(), raising=False)
    monkeypatch.setattr(status_json.ct, 'get_last_error', lambda: code, raising=False)
    monkeypatch.setattr(status_json.ct, 'WinError', lambda value: sharing_error(value), raising=False)


def test_partial_windows_move_finishes_complete_snapshot(tmp_path, monkeypatch):
    path = tmp_path/'awake.json'
    temporary = tmp_path/'complete.tmp'
    path.write_text('{"version": "old"}', encoding='utf-8')
    temporary.write_text('{"version": "new"}', encoding='utf-8')
    failed_replace_api(monkeypatch, 1176, path.unlink)
    status_json._windows_replace_snapshot(temporary, path)
    assert json.loads(path.read_text(encoding='utf-8')) == {'version': 'new'}
    assert not temporary.exists()


@pytest.mark.parametrize('code', [1175, 1176, 1177])
def test_other_partial_replace_outcomes_still_raise_and_retain_files(tmp_path, monkeypatch, code):
    path = tmp_path/'awake.json'
    temporary = tmp_path/'complete.tmp'
    path.write_text('{"version": "old"}', encoding='utf-8')
    temporary.write_text('{"version": "new"}', encoding='utf-8')
    failed_replace_api(monkeypatch, code)
    with pytest.raises(OSError) as raised:
        status_json._windows_replace_snapshot(temporary, path)
    assert raised.value.winerror == code
    assert json.loads(path.read_text(encoding='utf-8')) == {'version': 'old'}
    assert json.loads(temporary.read_text(encoding='utf-8')) == {'version': 'new'}


def test_partial_replace_without_complete_temporary_is_not_accepted(tmp_path, monkeypatch):
    path = tmp_path/'awake.json'
    temporary = tmp_path/'absent.tmp'
    failed_replace_api(monkeypatch, 1176)
    with pytest.raises(OSError) as raised:
        status_json._windows_replace_snapshot(temporary, path)
    assert raised.value.winerror == 1176
    assert not path.exists() and not temporary.exists()


def handle_rename_api(monkeypatch, code=0, *, open_error=False):
    calls = []
    def create(*args):
        calls.append(('open', args))
        return ct.c_void_p(-1).value if open_error else 123
    def rename(handle, kind, buffer, length):
        info = status_json._FileRenameInfo.from_buffer(buffer)
        name = ct.string_at(ct.addressof(buffer) + status_json._FileRenameInfo.FileName.offset,
                            info.FileNameLength).decode('utf-16-le')
        calls.append(('rename', handle, kind, info.Flags, info.RootDirectory, name,
                      info.FileNameLength, length))
        return int(code == 0)
    def close(handle):
        calls.append(('close', handle))
        return 1
    class Kernel:
        CreateFileW = staticmethod(create)
        SetFileInformationByHandle = staticmethod(rename)
        CloseHandle = staticmethod(close)
    monkeypatch.setattr(status_json.ct, 'WinDLL', lambda *a, **kw: Kernel(), raising=False)
    monkeypatch.setattr(status_json.ct, 'get_last_error', lambda: code, raising=False)
    monkeypatch.setattr(status_json.ct, 'WinError', lambda value: sharing_error(value), raising=False)
    return calls


def test_extended_rename_preserves_utf16_name_and_closes_source_handle(tmp_path, monkeypatch):
    path, temporary = tmp_path/'状态-\U0001f9ea.json', tmp_path/'complete.tmp'
    calls = handle_rename_api(monkeypatch)
    monkeypatch.setattr(status_json, '_windows_legacy_replace_snapshot',
                        lambda *args: pytest.fail('Supported rename must not call ReplaceFileW'))
    status_json._windows_replace_snapshot(temporary, path)
    assert calls[0] == ('open', (str(temporary), 0x10000, 7, None, 3, 0x80, None))
    expected = str(path.absolute())
    assert calls[1][:7] == ('rename', 123, 22, 3, None, expected, len(expected.encode('utf-16-le')))
    assert calls[1][7] >= status_json._FileRenameInfo.FileName.offset + calls[1][6]
    assert calls[2] == ('close', 123) and len(calls) == 3


@pytest.mark.parametrize('code', [1, 50, 87])
def test_only_unsupported_rename_uses_legacy_publication(tmp_path, monkeypatch, code):
    calls = handle_rename_api(monkeypatch, code)
    legacy = []
    monkeypatch.setattr(status_json, '_windows_legacy_replace_snapshot',
                        lambda *args: legacy.append(args))
    path, temporary = tmp_path/'awake.json', tmp_path/'complete.tmp'
    status_json._windows_replace_snapshot(temporary, path)
    assert legacy == [(temporary, path)]
    assert calls[-1] == ('close', 123)


@pytest.mark.parametrize('code', [5, 32, 33, 1175, 1176, 1177])
def test_extended_rename_failure_keeps_inputs_and_never_uses_fallback(tmp_path, monkeypatch, code):
    path, temporary = tmp_path/'awake.json', tmp_path/'complete.tmp'
    path.write_text('{"version": "old"}', encoding='utf-8')
    temporary.write_text('{"version": "new"}', encoding='utf-8')
    calls = handle_rename_api(monkeypatch, code)
    monkeypatch.setattr(status_json, '_windows_legacy_replace_snapshot',
                        lambda *args: pytest.fail('An I/O failure is not an unsupported API'))
    with pytest.raises(OSError) as raised:
        status_json._windows_replace_snapshot(temporary, path)
    assert raised.value.winerror == code
    assert json.loads(path.read_text(encoding='utf-8')) == {'version': 'old'}
    assert json.loads(temporary.read_text(encoding='utf-8')) == {'version': 'new'}
    assert calls[-1] == ('close', 123)


def test_failed_source_open_never_renames_or_closes_invalid_handle(tmp_path, monkeypatch):
    calls = handle_rename_api(monkeypatch, 5, open_error=True)
    with pytest.raises(OSError) as raised:
        status_json._windows_rename_snapshot(tmp_path/'complete.tmp', tmp_path/'awake.json')
    assert raised.value.winerror == 5
    assert len(calls) == 1 and calls[0][0] == 'open'


def test_two_writers_and_reader_observe_only_complete_documents(tmp_path):
    path = tmp_path/'awake.json'
    status_json.write_json(path, dict(writer=-1, sequence=-1, payload='初始'))
    barrier = threading.Barrier(3)
    def writer(identity):
        barrier.wait()
        for sequence in range(64):
            status_json.write_json(path, dict(writer=identity, sequence=sequence,
                payload=f'{identity}:{sequence}:'+'状态'*128))
    def reader():
        barrier.wait()
        seen = []
        for _ in range(128):
            row = status_json.read_json(path)
            if row['writer'] != -1:
                assert row['payload'] == f"{row['writer']}:{row['sequence']}:"+'状态'*128
            seen.append(row)
        return seen
    with ThreadPoolExecutor(max_workers=3) as executor:
        first = executor.submit(writer, 0)
        second = executor.submit(writer, 1)
        reads = executor.submit(reader)
        first.result(); second.result()
        assert len(reads.result()) == 128
    assert status_json.read_json(path)['sequence'] == 63
    assert not list(tmp_path.glob('*.tmp'))


def test_process_writers_and_reader_share_complete_snapshots(tmp_path):
    path = tmp_path/'awake.json'
    status_json.write_json(path, dict(writer=-1, sequence=-1, payload='initial'))
    code = '''import importlib.util,json,os,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('status_transport',sys.argv[1])
status=importlib.util.module_from_spec(spec);spec.loader.exec_module(status)
path=Path(sys.argv[2]);role=int(sys.argv[3])
print('READY',flush=True)
assert sys.stdin.readline().strip()=='GO'
if role<2:
    for sequence in range(64):
        status.write_json(path,dict(writer=role,sequence=sequence,payload=f'{role}:{sequence}:'+'x'*1024))
    count=64
else:
    for sequence in range(128):
        row=status.read_json(path)
        if row['writer']!=-1:
            assert row['payload']==f"{row['writer']}:{row['sequence']}:"+'x'*1024
    count=128
print(json.dumps(dict(pid=os.getpid(),count=count)),flush=True)
'''
    children = [subprocess.Popen([sys.executable, '-B', '-u', '-c', code,
                status_json.__file__, str(path), str(role)], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8')
                for role in range(3)]
    for child in children:
        assert child.stdout.readline().strip() == 'READY'
    for child in children:
        child.stdin.write('GO\n')
        child.stdin.flush()
    results = []
    for child in children:
        output, errors = child.communicate()
        assert child.returncode == 0, errors
        results.append(json.loads(output))
    assert [row['count'] for row in results] == [64, 64, 128]
    assert len({row['pid'] for row in results}) == 3
    assert status_json.read_json(path)['sequence'] == 63
    assert not list(tmp_path.glob('*.tmp'))
