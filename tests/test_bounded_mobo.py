import json

import numpy as np
import pytest
import torch

pytest.importorskip('botorch')
from libmoon.solver.mobo.bounded_workflow import BudgetedOracle, resume_bounded, run_bounded


def quadratic(x):
    return np.column_stack((np.sum(x*x, axis=1), np.sum((x-1)**2, axis=1)))


def contract():
    return dict(identity='resume-quadratic-v1', bounds=[[0.,0.], [1.,1.]], n_obj=2, reference=[3.,3.])


def test_attempts_failures_duplicates_and_budget(tmp_path):
    calls = []
    def callback(x):
        calls.append(x.copy())
        if len(calls) == 2: raise RuntimeError('injected oracle failure')
        return np.column_stack((x[:, 0], 1-x[:, 0]))
    oracle = BudgetedOracle(callback, identity='fixture', bounds=[[0.], [1.]],
                            n_obj=2, budget=3, journal=tmp_path/'queries.jsonl')
    np.testing.assert_array_equal(oracle.evaluate(np.array([[.2], [.2]])), [[.2,.8],[.2,.8]])
    assert oracle.duplicates == 1
    with pytest.raises(RuntimeError): oracle.evaluate(np.array([[.7]]))
    with pytest.raises(ValueError): oracle.evaluate(np.array([[.1]]))
    assert len(calls) == 2 and oracle.attempted == 3 and oracle.succeeded == 2 and oracle.failed == 1
    events = [json.loads(s)['event'] for s in oracle.journal.read_text().splitlines()]
    assert events == ['contract','attempt','success','attempt','failure']


def test_sobol_partial_batch_and_no_revalidation_queries(tmp_path):
    def callback(x): return np.column_stack((x[:, 0] ** 2, (x[:, 0]-1) ** 2))
    result = run_bounded(callback, identity='fixture', bounds=[[0.], [1.]], n_obj=2,
                         reference=[2.,2.], output=tmp_path/'run', method='sobol',
                         budget=7, initial=4, batch=2)
    assert result['attempted'] == 7 and list(result['hv']) == ['4','6','7']
    data = np.load(tmp_path/'run/observations.npz')
    np.testing.assert_array_equal(data['y'], callback(data['x']))


def test_vlmop_physical_bounds_match_unit_source_formula():
    from libmoon.problem.synthetic.vlmop import VLMOP2
    problem = VLMOP2(n_var=5, lbound=-2*np.ones(5), ubound=2*np.ones(5))
    unit = np.array([[0]*5, [1]*5, [.5]*5, [.2,.3,.4,.5,.6]])
    x = 4 * unit - 2
    independent = np.stack([1-np.exp(-np.sum((x-sign/np.sqrt(5))**2,axis=1)) for sign in [1,-1]],axis=1)
    np.testing.assert_allclose(problem.evaluate(x), independent, rtol=0, atol=1e-15)
    np.testing.assert_allclose(problem.evaluate(torch.from_numpy(x)), independent, rtol=0, atol=1e-15)


@pytest.mark.parametrize('method', ['sobol', 'dirhvego'])
def test_recovery_matches_continuous_and_never_requeries(tmp_path, method):
    from libmoon.solver.mobo.bounded_workflow import _read_checkpoint
    common = contract()
    whole = run_bounded(quadratic, **common, output=tmp_path/'whole', method=method, initial=4, budget=9)
    calls = []
    def counted(x):
        calls.extend(x.tolist())
        return quadratic(x)
    run_bounded(counted, **common, output=tmp_path/'prefix', method=method, initial=4, budget=9, stop_after=6)
    assert len(calls) == 6
    before = (tmp_path/'prefix/checkpoint.json').read_bytes()
    resumed = resume_bounded(counted, tmp_path/'prefix/checkpoint.json', **common, output=tmp_path/'resumed')
    assert len(calls) == 9 and resumed['attempted'] == resumed['completed'] == 9
    assert (tmp_path/'prefix/checkpoint.json').read_bytes() == before
    a, _, _ = _read_checkpoint(tmp_path/'whole/checkpoint.json')
    b, _, _ = _read_checkpoint(tmp_path/'resumed/checkpoint.json')
    for key in ('config', 'x', 'y', 'initial_unit_design', 'sobol_generated', 'rng', 'hv', 'completed'):
        assert a[key] == b[key], key
    assert whole['hv'] == resumed['hv']
    assert whole['fit_seconds'] >= 0 and resumed['fit_seconds'] >= 0
    assert (whole['fit_seconds'] > 0) == (method == 'dirhvego')
    assert resumed['elapsed_seconds'] == pytest.approx(sum(resumed[k] for k in
        ('fit_seconds', 'acquisition_seconds', 'oracle_seconds', 'other_seconds')))
    journal = [json.loads(s) for s in (tmp_path/'resumed/queries.jsonl').read_text().splitlines()]
    assert sum(r['count'] for r in journal if r['event']=='attempt') == 9
    no_calls = lambda _: pytest.fail('Completed checkpoint must not query')
    resume_bounded(no_calls, tmp_path/'resumed/checkpoint.json', **common, output=tmp_path/'completed-copy')


@pytest.mark.parametrize('stop', [0, 4, 8])
def test_recovery_before_initial_and_at_boundaries(tmp_path, stop):
    common = contract()
    run_bounded(quadratic, **common, output=tmp_path/'prefix', method='sobol', initial=4, budget=9, stop_after=stop)
    calls = []
    def counted(x):calls.extend(x.tolist());return quadratic(x)
    result = resume_bounded(counted, tmp_path/'prefix/checkpoint.json', **common, output=tmp_path/'resume')
    assert len(calls) == 9-stop and result['remaining'] == 0


def test_mismatched_or_corrupt_state_is_rejected_without_queries(tmp_path):
    common = contract()
    run_bounded(quadratic, **common, output=tmp_path/'prefix', method='sobol', initial=4, budget=7, stop_after=4)
    source = tmp_path/'prefix/checkpoint.json'
    no_calls = lambda _: pytest.fail('Loading must not invoke oracle')
    for key, value in [('identity','different'), ('bounds',[[0.,0.],[2.,2.]]), ('reference',[4.,4.]), ('n_obj',3)]:
        with pytest.raises(ValueError):
            resume_bounded(no_calls, source, **dict(common, **{key:value}), output=tmp_path/key)
        assert not (tmp_path/key).exists()
    data = json.loads(source.read_text());data['state']['x'][0][0] += .01
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='corrupted'):
        resume_bounded(no_calls, source, **common, output=tmp_path/'corrupt')


def test_failure_or_uncommitted_query_cannot_be_silently_replayed(tmp_path):
    common = contract(); calls = []
    def failing(x):
        calls.extend(x.tolist())
        if len(calls)>4:raise RuntimeError('preserved failure')
        return quadratic(x)
    with pytest.raises(RuntimeError, match='preserved failure'):
        run_bounded(failing, **common, output=tmp_path/'failed', method='sobol', initial=4, budget=7)
    assert len(calls) == 6
    source=tmp_path/'failed/checkpoint.json'
    with pytest.raises(ValueError, match='Journal changed'):
        resume_bounded(failing, source, **common, output=tmp_path/'retry')
    assert len(calls) == 6 and not (tmp_path/'retry').exists()


def test_legacy_dirhvego_path_and_global_rng_are_preserved(tmp_path):
    import random
    from libmoon.solver.mobo.bounded_workflow import TimedDirHVEGO, _rng_state
    common = contract()
    torch.manual_seed(23); np.random.seed(23)
    engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=23)
    design = engine.draw(4).to(torch.float64)
    oracle = BudgetedOracle(quadratic, identity=common['identity'], bounds=common['bounds'], n_obj=2, budget=7, journal=tmp_path/'legacy.jsonl')
    solver = TimedDirHVEGO(oracle, design, 7, 2, ref_point=common['reference'], n_partitions=8, moead_iterations=3)
    solver.acquisition_seconds = 0.
    legacy = solver.solve()
    random.seed(101); torch.manual_seed(102); np.random.seed(103)
    before = json.dumps(_rng_state())
    run_bounded(quadratic, **common, output=tmp_path/'new', method='dirhvego', initial=4, budget=7)
    assert json.dumps(_rng_state()) == before
    with np.load(tmp_path/'new/observations.npz') as data:
        np.testing.assert_array_equal(data['x'], legacy['x'])
        np.testing.assert_array_equal(data['y'], legacy['y'])


def test_invalid_pause_does_not_start_queries(tmp_path):
    with pytest.raises(ValueError, match='boundary'):
        run_bounded(lambda _:pytest.fail('Invalid boundary must not query'), **contract(), output=tmp_path/'invalid', method='sobol', initial=4, budget=9, stop_after=5)
    assert not (tmp_path/'invalid').exists()
