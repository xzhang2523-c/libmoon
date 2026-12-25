"""Contracts of the source bridges: random streams, complete state, oracle cost."""
import copy
import json
import sys

import numpy as np
import pytest
import torch

from libmoon.problem.synthetic.vlmop import VLMOP2
from libmoon.solver.psl.workflow import ConditionalPSLWorkflow


def equal(a, b):
    if isinstance(a, torch.Tensor): return torch.equal(a, b)
    if isinstance(a, dict): return a.keys() == b.keys() and all(equal(v, b[k]) for k, v in a.items())
    if isinstance(a, (tuple, list)): return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize('rule', ['ls', 'tche', 'epo', 'pmgda'])
def test_psl_complete_recovery_and_caller_rng(rule, tmp_path):
    before = torch.get_rng_state().clone()
    a = ConditionalPSLWorkflow(VLMOP2(3), identity='test', rule=rule, seed=4, batch_size=7)
    a.step(); a.save(tmp_path/'state.pt')
    b = ConditionalPSLWorkflow(VLMOP2(3), identity='test', rule=rule, seed=4, batch_size=7)
    b.load(tmp_path/'state.pt')
    a.step(); b.step()
    assert equal(a.state_dict(), b.state_dict())
    assert torch.equal(before, torch.get_rng_state())
    x, y = a.predict([[.2, .8], [.5, .5]])
    assert x.shape == (2, 3) and y.shape == (2, 2)
    c = ConditionalPSLWorkflow(VLMOP2(3), identity='different', rule=rule, seed=4, batch_size=7)
    with pytest.raises(ValueError, match='contract'): c.load(tmp_path/'state.pt')


@pytest.mark.parametrize('rule', ['epo', 'pmgda'])
def test_psl_preference_step_matches_inherited_same_state(rule, monkeypatch):
    from libmoon.solver.psl.core_psl import BasePSLSolver
    seed, batch = 4, 3
    new = ConditionalPSLWorkflow(VLMOP2(3), identity='same-state', rule=rule,
                                 seed=seed, batch_size=batch)
    reference = BasePSLSolver(VLMOP2(3), device='cpu', batch_size=batch,
                              epoch=1, solver_name=rule)
    reference.model.load_state_dict(copy.deepcopy(new.model.state_dict()))
    fixed_prefs = np.random.RandomState(seed).dirichlet(np.ones(2), batch)
    monkeypatch.setattr(np.random, 'dirichlet', lambda *a, **kw: fixed_prefs)
    _, losses = reference.solve()
    event = new.step()
    assert event['loss'] == losses[0]
    assert event['objective_vector_evaluations'] == 2*batch
    assert equal(reference.model.state_dict(), new.model.state_dict())
    assert equal(reference.optimizer.state_dict(), new.optimizer.state_dict())


def test_psl_generate_does_not_evaluate_objective():
    problem = VLMOP2(3)
    original = problem.evaluate
    calls = []
    def counted(x):
        calls.append(len(x)); return original(x)
    problem.evaluate = counted
    workflow = ConditionalPSLWorkflow(problem, identity='counted', rule='tche', batch_size=3)
    x = workflow.generate([[.2, .8], [.5, .5]])
    assert x.shape == (2, 3) and not calls
    expected_x, y = workflow.predict([[.2, .8], [.5, .5]])
    np.testing.assert_array_equal(x, expected_x)
    assert y.shape == (2, 2) and calls == [2]


def test_psl_failed_preference_solve_requires_recovery(tmp_path, monkeypatch):
    from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore
    a = ConditionalPSLWorkflow(VLMOP2(3), identity='failure', rule='pmgda', seed=4, batch_size=3)
    a.save(tmp_path/'before.pt')
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs): raise RuntimeError('injected solver failure')
        patch.setattr(PMGDACore, 'get_alpha', fail)
        with pytest.raises(RuntimeError, match='injected solver failure'):
            a.step()
    assert a.last_failure['phase'] == 'preference_core'
    assert a.last_failure['core_input']['index'] == 0
    with pytest.raises(RuntimeError, match='checkpoint recovery'): a.step()
    with pytest.raises(RuntimeError, match='checkpoint recovery'): a.save(tmp_path/'invalid.pt')
    a.load(tmp_path/'before.pt')
    a.step()
    assert a.completed == 1 and not a.failed


def test_psl_preference_checkpoint_rejects_changed_core_config(tmp_path, monkeypatch):
    a = ConditionalPSLWorkflow(VLMOP2(3), identity='binding', rule='pmgda', batch_size=3)
    a.save(tmp_path/'before.pt')
    original = type(tmp_path).read_bytes
    def changed_config(path):
        content = original(path)
        return content+b' ' if path.as_posix().endswith('/config/pmgda.json') else content
    monkeypatch.setattr(type(tmp_path), 'read_bytes', changed_config)
    b = ConditionalPSLWorkflow(VLMOP2(3), identity='binding', rule='pmgda', batch_size=3)
    with pytest.raises(ValueError, match='runtime differs'):
        b.load(tmp_path/'before.pt')


def test_psl_example_preserves_periodic_checkpoint_and_failure(tmp_path, monkeypatch):
    from examples import conditional_psl_workflow as example
    from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore
    old_alpha = PMGDACore.get_alpha
    calls = 0
    def fail_on_second_update(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 129:
            raise RuntimeError('injected second-update failure')
        return old_alpha(self, *args, **kwargs)
    monkeypatch.setattr(PMGDACore, 'get_alpha', fail_on_second_update)
    monkeypatch.setattr(sys, 'argv', ['conditional_psl_workflow', '--output',
        str(tmp_path/'run'), '--rule', 'pmgda', '--updates', '2', '--checkpoint-every', '1'])
    with pytest.raises(RuntimeError, match='injected second-update failure'):
        example.main()
    state = torch.load(tmp_path/'run/checkpoint.pt', map_location='cpu', weights_only=True)
    failure = json.loads((tmp_path/'run/failure.json').read_text(encoding='utf-8'))
    assert state['completed'] == 1
    assert failure['completed'] == 1 and failure['phase'] == 'preference_core'
    assert failure['core_input']['index'] == 0
    assert 'solver_diagnostics' in failure['core_input']


def test_mobo_empty_boundary_resume_cost_and_failed_journal(tmp_path):
    pytest.importorskip('botorch')
    from libmoon.solver.mobo.upstream_workflow import run_upstream
    calls = []
    def callback(x):
        calls.append(len(x))
        return np.column_stack((x[:, 0], 1-x[:, 0]))
    args = dict(identity='fixture', bounds=[[0.], [1.]], n_obj=2,
                seed=3, budget=10, batch=5)
    first = tmp_path/'empty'
    a = run_upstream(callback, **args, output=first, stop_after=0)
    assert a['completed'] == 0 and not calls
    b = run_upstream(callback, **args, output=tmp_path/'done', checkpoint=first/'checkpoint.json')
    assert b['completed'] == 10 and calls == [10]
    with (first/'queries.jsonl').open('a') as f: f.write(json.dumps(dict(event='attempt'))+'\n')
    with pytest.raises(ValueError, match='journal'):
        run_upstream(callback, **args, output=tmp_path/'refused', checkpoint=first/'checkpoint.json')
    assert calls == [10] and not (tmp_path/'refused').exists()
