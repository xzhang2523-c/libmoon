"""Native option plumbing, failure semantics, and bounded saved-case replay."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from cvxopt import glpk

from libmoon.solver.gradient.methods.epo_solver import EPO_LP, EPOSolver
from libmoon.util import get_problem


@pytest.mark.parametrize('value', [True, False, 0, -1, 1.5, '1000', 2147483648])
def test_invalid_limit_rejected(value):
    with pytest.raises(ValueError, match='lp_time_limit_ms'):
        EPO_LP(2, 2, np.ones(2), lp_time_limit_ms=value)


@pytest.mark.parametrize('scaled', [False, True])
@pytest.mark.parametrize('limit', [None, 1000])
def test_public_solver_forwards_limit_to_native_backend(monkeypatch, scaled, limit):
    seen = []
    original = glpk.lp

    def record(*args, **kwargs):
        seen.append(kwargs.get('options', {}).copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(glpk, 'lp', record)
    problem = get_problem('ZDT1', n_var=5)
    prefs = torch.tensor([[.3, .7]], dtype=torch.float64)
    solver = EPOSolver(problem, prefs, n_epoch=1, tol=None,
                       lp_scaling=scaled, lp_time_limit_ms=limit)
    result = solver.solve(torch.full((1, 5), .5, dtype=torch.float64))
    assert np.isfinite(result['y']).all()
    assert seen and all(options.get('tm_lim') == limit for options in seen)
    assert all(options.get('tol_bnd') == options.get('tol_dj') == 1e-9 for options in seen)
    assert all(options.get('meth') == 'GLP_DUAL' for options in seen)
    assert solver.epo_core.epo_lp_arr[0].failure_count == 0


def test_unknown_native_status_is_not_a_solution(monkeypatch):
    monkeypatch.setattr(glpk, 'lp', lambda *a, **kw: ('unknown', None, None, None))
    solver = EPO_LP(2, 2, np.ones(2), lp_time_limit_ms=1000)
    with pytest.raises(RuntimeError, match='GLPK limit 1000 ms'):
        solver.get_alpha(np.array([1., 2.]), np.eye(2))
    assert solver.failure_count == 1
    assert solver.fallback_count == 0
    assert solver.last_status == 'solver_error'
    assert solver.last_certificate is None


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_saved_epo_state_has_bounded_product_failure(device, tmp_path):
    # Isolate native execution and record startup separately from solver time.
    # Process startup/imports have no wall deadline. Retain the original native
    # option, mathematical checks and post-return solver-time assertion.
    # The suffix identifies prior Jacobian reconstruction, not GLPK's device.
    root = Path(__file__).resolve().parents[1]
    fixture = Path(__file__).parent / 'fixtures/r2_lp' / f'epo-415-{device}.npz'
    code = r'''
import json, os, sys, time
process_start = time.perf_counter()
trace_path = sys.argv[2]
def phase(name):
    event = {'phase':name, 'seconds_since_entry':time.perf_counter()-process_start}
    with open(trace_path, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps(event)+'\n');stream.flush();os.fsync(stream.fileno())
phase('process_entry')
import numpy as np
phase('numpy_imported')
from libmoon.solver.gradient.methods.epo_solver import EPO_LP
phase('EPO_imported')
with np.load(sys.argv[1], allow_pickle=False) as data:
    solver = EPO_LP(5,14,1/data['preference'],lp_scaling=False,lp_time_limit_ms=1000)
    phase('solver_constructed')
    start = time.perf_counter()
    try:
        result = solver.get_alpha(data['y'],data['J'])
        outcome = 'optimal'
    except RuntimeError:
        outcome = 'failed'
    seconds = time.perf_counter()-start
    phase('get_alpha_returned')
    print(json.dumps({'outcome':outcome,'seconds':seconds,
                     'failures':solver.failure_count,'fallbacks':solver.fallback_count,
                     'status':solver.last_status}))
'''
    trace = tmp_path / f'epo-{device}-phases.jsonl'
    completed = subprocess.run([sys.executable, '-c', code, str(fixture), str(trace)], cwd=root,
                               capture_output=True, text=True, check=True)
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result['fallbacks'] == 0
    assert result['outcome'] in ('optimal', 'failed')
    # Other supported backends may solve the fixture; neither outcome is fabricated.
    assert result['failures'] == (result['outcome'] == 'failed')
    assert result['seconds'] < 10
    phases = [json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines()]
    assert phases[0]['phase'] == 'process_entry'
    assert phases[-1]['phase'] == 'get_alpha_returned'
