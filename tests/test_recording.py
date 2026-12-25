"""Optional observation must not alter updates, stopping, or numerical failures."""
import numpy as np
import pytest
import torch

from libmoon.problem.synthetic.zdt import ZDT1
from libmoon.solver.gradient.methods import GradientCallbackSolver, EPOSolver, MGDAUBSolver
from libmoon.solver.gradient.methods.base_solver import GradAggSolver
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver


DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))]


class ObservedProblem:
    """Independent test observer; not the solver's optional result history."""
    def __init__(self):
        self.problem = ZDT1(n_var=4)
        self.trace = []

    def __getattr__(self, name):
        return getattr(self.problem, name)

    def evaluate(self, x):
        y = self.problem.evaluate(x)
        self.trace.append((x.detach().clone(), y.detach().clone()))
        return y


def solver(method, problem, prefs, **options):
    if method in ('ls', 'tche'):
        return GradAggSolver(problem, prefs, agg_name='LS' if method == 'ls' else 'Tche', **options)
    if method == 'pmgda':
        # This observer checks the fixed-budget Adam evaluation schedule.
        options['update_rule'] = 'legacy_adam'
    return {'mgda': MGDAUBSolver, 'epo': EPOSolver, 'pmgda': PMGDASolver}[method](problem, prefs, **options)


@pytest.mark.parametrize('method', ['ls', 'tche', 'mgda', 'epo', 'pmgda'])
@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('tol', [None, 10.0])
def test_recording_preserves_every_update_and_stopping(method, device, tol, monkeypatch):
    from libmoon.solver.gradient.methods import base_solver
    x = torch.tensor([[.15, .2, .3, .4], [.7, .4, .2, .3]], device=device, dtype=torch.float64)
    prefs = torch.tensor([[.25, .75], [.7, .3]], device=device, dtype=torch.float64)
    original = x.clone()
    full, lean = ObservedProblem(), ObservedProblem()
    options = dict(step_size=.01, n_epoch=8, tol=tol, hv_ref=[1.2, 10.])
    recorded = solver(method, full, prefs, **options).solve(x)  # default remains full
    def no_indicator(*args, **kwargs):
        raise AssertionError('History-disabled solve must not even construct optional HV')
    monkeypatch.setattr(base_solver, 'HV', no_indicator)
    unrecorded = solver(method, lean, prefs, record_history=False, **options).solve(x)
    count = 8 if tol is None else 1
    assert recorded['n_iter'] == unrecorded['n_iter'] == count
    assert recorded['stop_reason'] == unrecorded['stop_reason'] == ('max_epochs' if tol is None else 'step_tolerance')
    assert len(full.trace) == len(lean.trace) == count+1
    for left, right in zip(full.trace, lean.trace):
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    for name in ('x', 'y', 'hv_ref'):
        np.testing.assert_array_equal(recorded[name], unrecorded[name])
    for name in ('y_history', 'hv_history', 'step_norm_history'):
        assert len(recorded[name]) == count and unrecorded[name] == []
    assert recorded['record_history'] is True and unrecorded['record_history'] is False
    torch.testing.assert_close(x, original, rtol=0, atol=0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_callback_inputs_are_unchanged_by_recording(device, dtype):
    x = torch.full((2, 4), .3, dtype=dtype, device=device)
    preferences = torch.tensor([[.2, .8], [.7, .3]], dtype=dtype, device=device)
    traces, results = [], []
    for enabled in (True, False):
        trace = []
        def callback(**inputs):
            trace.append(inputs)
            return torch.einsum('km,kmn->kn', inputs['preferences'], inputs['jacobian'])
        results.append(GradientCallbackSolver(ZDT1(n_var=4), preferences, callback,
            preference_meaning='scalarization_weights', hv_ref=[1.2, 10.],
            record_history=enabled, n_epoch=5).solve(x))
        traces.append(trace)
    assert len(traces[0]) == len(traces[1]) == 5
    for a, b in zip(*traces):
        assert a['iteration'] == b['iteration']
        for key in ('jacobian', 'decisions', 'losses', 'preferences'):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    np.testing.assert_array_equal(results[0]['x'], results[1]['x'])


@pytest.mark.parametrize('device', DEVICES)
def test_no_per_step_numpy_observation_for_scalarization(device, monkeypatch):
    calls = []
    original = torch.Tensor.numpy
    def count_numpy(tensor, *args, **kwargs):
        calls.append(tuple(tensor.shape))
        return original(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'numpy', count_numpy)
    problem = ZDT1(n_var=4)
    prefs = torch.tensor([[.5, .5]], device=device)
    result = GradAggSolver(problem, prefs, n_epoch=7, tol=None, record_history=False).solve(torch.full((1, 4), .3, device=device))
    assert result['n_iter'] == 7
    assert calls == [(1, 4), (1, 2)]  # only final x and y, independent of update count


@pytest.mark.parametrize('enabled', [True, False])
def test_nonfinite_update_is_still_rejected(enabled):
    class BadGradient(ZDT1):
        def evaluate(self, x):
            if x.requires_grad:
                x.register_hook(lambda grad: torch.full_like(grad, float('nan')))
            return super().evaluate(x)
    with pytest.raises(RuntimeError, match='nonfinite update'):
        GradAggSolver(BadGradient(n_var=4), torch.tensor([[.5, .5]]),
            n_epoch=2, record_history=enabled).solve(torch.full((1, 4), .3))


@pytest.mark.parametrize('bad', [0, None, 'false'])
def test_recording_requires_explicit_boolean(bad):
    with pytest.raises(ValueError, match='record_history must be a bool'):
        GradAggSolver(ZDT1(n_var=4), torch.tensor([[.5, .5]]), record_history=bad)
