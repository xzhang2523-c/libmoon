"""AC-only Windows idle-sleep guard bound to one process incarnation.

No display request, startup registration, elevated rights, or experiment changes.
Uses an OS process handle (not PID polling) and verifies its creation FILETIME.
"""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
from datetime import datetime, timezone
import os
from pathlib import Path

if __package__:
    from .status_json import write_json
else:
    from status_json import write_json


class ReasonUnion(ct.Union):
    _fields_ = [('simple', wt.LPWSTR), ('detailed_storage', ct.c_uint64 * 3)]


class ReasonContext(ct.Structure):
    _fields_ = [('version', wt.ULONG), ('flags', wt.DWORD), ('reason', ReasonUnion)]


class PowerStatus(ct.Structure):
    _fields_ = [('ac', wt.BYTE), ('battery_flags', wt.BYTE), ('percent', wt.BYTE),
                ('reserved', wt.BYTE), ('life_seconds', wt.DWORD), ('full_seconds', wt.DWORD)]


def api():
    kernel = ct.WinDLL('kernel32', use_last_error=True)
    signatures = {
        'OpenProcess': ([wt.DWORD, wt.BOOL, wt.DWORD], wt.HANDLE),
        'GetProcessTimes': ([wt.HANDLE] + [ct.POINTER(wt.FILETIME)] * 4, wt.BOOL),
        'WaitForSingleObject': ([wt.HANDLE, wt.DWORD], wt.DWORD),
        'CreateMutexW': ([ct.c_void_p, wt.BOOL, wt.LPCWSTR], wt.HANDLE),
        'GetSystemPowerStatus': ([ct.POINTER(PowerStatus)], wt.BOOL),
        'PowerCreateRequest': ([ct.POINTER(ReasonContext)], wt.HANDLE),
        'PowerSetRequest': ([wt.HANDLE, ct.c_int], wt.BOOL),
        'PowerClearRequest': ([wt.HANDLE, ct.c_int], wt.BOOL),
        'CloseHandle': ([wt.HANDLE], wt.BOOL),
    }
    for name, (args, result) in signatures.items():
        function = getattr(kernel, name); function.argtypes = args; function.restype = result
    return kernel


def require(value):
    if not value:
        raise ct.WinError(ct.get_last_error())
    return value


def process_creation(kernel, handle):
    times = [wt.FILETIME() for _ in range(4)]
    require(kernel.GetProcessTimes(handle, *(ct.byref(t) for t in times)))
    return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime


def run(target_pid, expected_creation, status_path):
    kernel = api()
    target = mutex = request = None
    held = set()
    outcome = 'starting'; previous = None; failure = None; ac_online = None
    reason_text = 'LibMOON active training: prevent idle sleep on AC; allow display off'
    def report(state):
        status_path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(updated_at=datetime.now(timezone.utc).isoformat(), guard_pid=os.getpid(),
                    target_pid=target_pid, target_creation_filetime=expected_creation,
                    status=state, ac_online=ac_online, held_request_types=sorted(held),
                    display_required=False, reason=reason_text, error=failure)
        write_json(status_path, data)
    try:
        target = require(kernel.OpenProcess(0x00100000 | 0x1000, False, target_pid))
        if process_creation(kernel, target) != expected_creation:
            raise ValueError('Target PID was reused or creation identity does not match')
        mutex = require(kernel.CreateMutexW(None, False, f'Local\\LibMOONAwake-{target_pid}-{expected_creation}'))
        if ct.get_last_error() == 183:
            raise RuntimeError('A guard already owns this training process')
        context = ReasonContext(); context.version = 0; context.flags = 1
        context.reason.simple = reason_text
        request = kernel.PowerCreateRequest(ct.byref(context))
        if request == ct.c_void_p(-1).value or not request:
            raise ct.WinError(ct.get_last_error())
        while True:
            wait = kernel.WaitForSingleObject(target, 0)
            if wait == 0:
                outcome = 'released_target_exited'; break
            if wait != 258:
                raise ct.WinError(ct.get_last_error())
            power = PowerStatus(); require(kernel.GetSystemPowerStatus(ct.byref(power)))
            ac_online = power.ac == 1
            if ac_online:
                for kind in (1, 3):  # SYSTEM_REQUIRED and EXECUTION_REQUIRED; no DISPLAY_REQUIRED
                    if kind not in held:
                        require(kernel.PowerSetRequest(request, kind)); held.add(kind)
                state = 'holding_on_ac'
            else:
                for kind in list(held):
                    require(kernel.PowerClearRequest(request, kind)); held.remove(kind)
                state = 'released_on_battery_or_unknown_power'
            if state != previous:
                report(state); previous = state
            wait = kernel.WaitForSingleObject(target, 2000)
            if wait == 0:
                outcome = 'released_target_exited'; break
            if wait != 258:
                raise ct.WinError(ct.get_last_error())
    except BaseException as exc:
        failure = f'{type(exc).__name__}: {exc}'; outcome = 'failed'
        raise
    finally:
        if request and request != ct.c_void_p(-1).value:
            for kind in list(held):
                kernel.PowerClearRequest(request, kind)
            kernel.CloseHandle(request); held.clear()
        if mutex:
            kernel.CloseHandle(mutex)
        if target:
            kernel.CloseHandle(target)
        report(outcome)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--creation-filetime', type=int, required=True)
    parser.add_argument('--status', type=Path, required=True)
    args = parser.parse_args()
    run(args.pid, args.creation_filetime, args.status.resolve())
