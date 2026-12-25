"""Complete status JSON snapshots with Windows shared file handling.

Windows access/sharing/lock conflicts and a reader's brief missing-name window
are retried for a fixed number of file-operation attempts. Persistent errors
and malformed JSON remain errors.
This helper does not change worker lifetimes, polling policy or status values.
"""
from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes as wt
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


_SHARING_ATTEMPTS = 8
_SHARING_ERRORS = {5, 32, 33}  # ACCESS_DENIED, SHARING_VIOLATION, LOCK_VIOLATION


def _retry_sharing_conflict(operation, *, retry_missing=False):
    retry_errors = _SHARING_ERRORS | {2} if retry_missing else _SHARING_ERRORS
    for attempt in range(_SHARING_ATTEMPTS):
        try:
            return operation()
        except OSError as error:
            if (getattr(error, 'winerror', None) not in retry_errors
                    or attempt == _SHARING_ATTEMPTS - 1):
                raise
            time.sleep(.01)


def _owned_file(descriptor, mode, **kwargs):
    try:
        return os.fdopen(descriptor, mode, **kwargs)
    except BaseException:
        os.close(descriptor)
        raise


def _windows_shared_reader(path):
    import msvcrt

    kernel = ct.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p,
                                  wt.DWORD, wt.DWORD, wt.HANDLE]
    kernel.CreateFileW.restype = wt.HANDLE
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    kernel.CloseHandle.restype = wt.BOOL
    # FILE_SHARE_DELETE allows the writer's rename/replace while this snapshot
    # is open. No child can inherit the handle (NULL security attributes).
    handle = kernel.CreateFileW(str(path), 0x80000000, 1 | 2 | 4, None, 3, 0x80, None)
    if handle == ct.c_void_p(-1).value:
        error = ct.WinError(ct.get_last_error())
        error.filename = str(path)
        raise error
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    # Ownership now belongs to the descriptor; closing its file object closes
    # both the descriptor and native handle, including on read/parse failures.
    return _owned_file(descriptor, 'rb')


@contextmanager
def _shared_reader(path):
    stream = _windows_shared_reader(path) if os.name == 'nt' else path.open('rb')
    with stream:
        yield stream


def read_json(path):
    """Read one complete snapshot; a missing or invalid document raises."""
    path = Path(path)

    def read():
        with _shared_reader(path) as stream:
            return stream.read()

    # Capture bytes under the publication mutex, including on filesystems
    # that require the legacy multi-step replacement fallback. Parsing needs
    # no lock once this snapshot's handle has closed.
    with _writer_lock(path):
        payload = _retry_sharing_conflict(read, retry_missing=True)
    return json.loads(payload.decode('utf-8-sig'))


class _FileRenameInfo(ct.Structure):
    # DWORD stays 32 bits even when inspecting this layout on POSIX hosts.
    _fields_ = [('Flags', ct.c_uint32), ('RootDirectory', ct.c_void_p),
                ('FileNameLength', ct.c_uint32), ('FileName', ct.c_ubyte * 1)]


def _windows_rename_snapshot(temporary, path):
    """Rename once while retaining old handles; False means unsupported API."""
    name = str(path.absolute()).encode('utf-16-le')
    buffer = ct.create_string_buffer(ct.sizeof(_FileRenameInfo) + len(name))
    info = _FileRenameInfo.from_buffer(buffer)
    # REPLACE_IF_EXISTS | POSIX_SEMANTICS: old handles keep the old file;
    # subsequent opens of the target name refer to the complete new file.
    info.Flags = 1 | 2
    info.RootDirectory = None
    info.FileNameLength = len(name)
    ct.memmove(ct.addressof(buffer) + _FileRenameInfo.FileName.offset, name, len(name))
    kernel = ct.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p,
                                  wt.DWORD, wt.DWORD, wt.HANDLE]
    kernel.CreateFileW.restype = wt.HANDLE
    kernel.SetFileInformationByHandle.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD]
    kernel.SetFileInformationByHandle.restype = wt.BOOL
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    kernel.CloseHandle.restype = wt.BOOL
    # DELETE permission on our complete temporary file; no inherited handle.
    handle = kernel.CreateFileW(str(temporary), 0x10000, 1 | 2 | 4, None, 3, 0x80, None)
    if handle == ct.c_void_p(-1).value:
        error = ct.WinError(ct.get_last_error())
        error.filename = str(temporary)
        raise error
    try:
        if kernel.SetFileInformationByHandle(handle, 22, buffer, ct.sizeof(buffer)):
            return True  # FileRenameInfoEx
        code = ct.get_last_error()
        if code in (1, 50, 87):  # unsupported operation/class on an older filesystem
            return False
        error = ct.WinError(code)
        error.filename = str(path)
        raise error
    finally:
        kernel.CloseHandle(handle)


def _windows_legacy_replace_snapshot(temporary, path):
    kernel = ct.WinDLL('kernel32', use_last_error=True)
    kernel.ReplaceFileW.argtypes = [wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
                                   ct.c_void_p, ct.c_void_p]
    kernel.ReplaceFileW.restype = wt.BOOL
    # Unlike MoveFileEx (os.replace), ReplaceFile supports replacing this
    # shared-open destination. Flags 0 retain the normal ACL/error checks.
    if kernel.ReplaceFileW(str(path), str(temporary), None, 0, None, None):
        return
    code = ct.get_last_error()
    # Without a backup, documented error1176 can remove the old destination
    # while leaving our complete replacement at its original temporary name.
    # Finish only that verified state under the caller's path mutex. Other
    # partial outcomes still raise and retain their diagnostic files.
    partial_move = code == 1176 and not path.exists() and temporary.is_file()
    if code not in (2, 3) and not partial_move:
        error = ct.WinError(code)
        error.filename = str(path)
        raise error
    temporary.replace(path)


def _windows_replace_snapshot(temporary, path):
    if not _windows_rename_snapshot(temporary, path):
        _windows_legacy_replace_snapshot(temporary, path)


def _replace_snapshot(temporary, path):
    if os.name == 'nt':
        _windows_replace_snapshot(temporary, path)
    else:
        temporary.replace(path)


@contextmanager
def _writer_lock(path):
    """Serialize publications and byte reads, including across Windows processes."""
    if os.name != 'nt':
        yield None
        return
    kernel = ct.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.argtypes = [ct.c_void_p, wt.BOOL, wt.LPCWSTR]
    kernel.CreateMutexW.restype = wt.HANDLE
    kernel.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    kernel.WaitForSingleObject.restype = wt.DWORD
    kernel.ReleaseMutex.argtypes = [wt.HANDLE]
    kernel.ReleaseMutex.restype = wt.BOOL
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    kernel.CloseHandle.restype = wt.BOOL
    key = hashlib.sha256(str(path.resolve()).casefold().encode('utf-8')).hexdigest()
    handle = kernel.CreateMutexW(None, False, 'Local\\LibMOONStatusWrite-' + key)
    if not handle:
        raise ct.WinError(ct.get_last_error())
    try:
        result = kernel.WaitForSingleObject(handle, 0xffffffff)
        if result not in (0, 0x80):  # acquired, or acquired after owner exit
            raise ct.WinError(ct.get_last_error())
        try:
            yield handle
        finally:
            if not kernel.ReleaseMutex(handle):
                raise ct.WinError(ct.get_last_error())
    finally:
        kernel.CloseHandle(handle)


def write_json(path, data):
    """Publish a complete document from a unique same-directory temporary file."""
    path = Path(path)
    payload = json.dumps(data, indent=2) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    with _owned_file(descriptor, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write(payload)
    # A real publication failure stays an error. Retain its unpublished file
    # for diagnosis, including Windows' documented partial-replacement errors.
    with _writer_lock(path):
        _retry_sharing_conflict(lambda: _replace_snapshot(temporary, path))
