"""One design and query contract across bounded and inherited MOBO methods."""
import json

import numpy as np
import pytest

pytest.importorskip('botorch')
from libmoon.metrics import compute_hv
from libmoon.solver.mobo.unified_workflow import resume_mobo, run_mobo


DESIGN = np.array([[.1,.2],[.3,.7],[.6,.4],[.9,.8]], dtype=np.float64)
BOUNDS = [[-2.,-1.],[2.,3.]]
OPTIONS = dict(n_steps=2, n_pref_update=4, n_candidate=6)


def objectives(x):
    return np.column_stack((np.sum(x*x,axis=1),np.sum((x-.5)**2,axis=1)))


def common():
    return dict(identity='shared-design-test', bounds=BOUNDS, n_obj=2, reference=[20.,20.])


@pytest.mark.parametrize('method', ['sobol', 'dirhvego', 'psldirhvei', 'pslmobo'])
def test_common_design_budget_and_resume_without_requery(tmp_path, method):
    options = OPTIONS if method.startswith('psl') else None
    args = dict(**common(), method=method, seed=5, budget=8, batch=2,
                initial_design=DESIGN, solver_options=options)
    whole = run_mobo(objectives, **args, output=tmp_path/'whole')
    calls = []
    def observed(x):
        calls.extend(x.copy().tolist()); return objectives(x)
    prefix = run_mobo(observed, **args, output=tmp_path/'prefix', stop_after=6)
    assert prefix['attempted'] == prefix['completed'] == len(calls) == 6
    expected_x = np.asarray(BOUNDS[0]) + DESIGN*(np.asarray(BOUNDS[1])-np.asarray(BOUNDS[0]))
    np.testing.assert_array_equal(np.asarray(calls[:4]), expected_x)
    before = (tmp_path/'prefix/checkpoint.json').read_bytes()
    wrong_reference = dict(common(), reference=[21., 21.])
    with pytest.raises(ValueError, match='[Cc]ontract'):
        resume_mobo(observed, tmp_path/'prefix/checkpoint.json', **wrong_reference,
                    output=tmp_path/'wrong-reference')
    assert len(calls) == 6 and not (tmp_path/'wrong-reference').exists()
    final = resume_mobo(observed, tmp_path/'prefix/checkpoint.json', **common(), output=tmp_path/'final')
    assert len(calls) == final['attempted'] == final['completed'] == 8
    assert final['remaining'] == final['failed'] == 0
    assert set(final['timing']) == {'elapsed_seconds', 'oracle_seconds', 'fit_seconds',
                                    'psl_seconds', 'acquisition_seconds'}
    assert all(value >= 0 for value in final['timing'].values())
    assert (tmp_path/'prefix/checkpoint.json').read_bytes() == before
    a = json.loads((tmp_path/'whole/checkpoint.json').read_text())['state']
    b = json.loads((tmp_path/'final/checkpoint.json').read_text())['state']
    assert a['config'] == b['config']
    assert a['initial_unit_design'] == b['initial_unit_design'] == DESIGN.tolist()
    np.testing.assert_array_equal(a['x'], b['x'])
    np.testing.assert_array_equal(a['y'], b['y'])
    assert whole['primary_hv'] == final['primary_hv']
    assert final['primary_hv'] == pytest.approx(compute_hv(np.asarray(b['y']), ref_point=[20.,20.]))
    no_calls = lambda _: pytest.fail('Completed checkpoint must not query')
    resume_mobo(no_calls, tmp_path/'final/checkpoint.json', **common(), output=tmp_path/'copy')


@pytest.mark.parametrize('design', [np.array([[0.,0.],[1.1,.5]]), np.array([[0.,0.],[np.nan,.5]])])
def test_unified_invalid_design_rejected_before_query(tmp_path, design):
    with pytest.raises(ValueError, match='Initial unit design'):
        run_mobo(lambda _:pytest.fail('invalid design queried'), **common(), method='sobol',
                 seed=0, budget=6, batch=2, initial_design=design, output=tmp_path/'invalid')
    assert not (tmp_path/'invalid').exists()


@pytest.mark.parametrize('method', ['sobol', 'pslmobo'])
def test_initial_duplicates_are_charged_and_reported(tmp_path, method):
    design = DESIGN.copy()
    design[1] = design[0]
    calls = []
    def observed(x):
        calls.extend(x.copy().tolist()); return objectives(x)
    result = run_mobo(observed, **common(), method=method, seed=5, budget=8,
                      batch=2, initial_design=design, stop_after=4,
                      output=tmp_path/'duplicate')
    assert len(calls) == result['attempted'] == result['completed'] == 4
    assert result['initial_queries_in_budget'] == 4
    assert result['duplicate_inputs'] == 1


@pytest.mark.parametrize('method', ['sobol', 'dirhvego', 'psldirhvei', 'pslmobo'])
def test_reuse_initial_observations_charges_budget_without_new_query(tmp_path, method):
    physical = np.asarray(BOUNDS[0])+DESIGN*(np.asarray(BOUNDS[1])-np.asarray(BOUNDS[0]))
    initial_y = objectives(physical)
    calls = []
    def counted(x):
        calls.extend(x.copy().tolist()); return objectives(x)
    options = OPTIONS if method.startswith('psl') else None
    args = dict(**common(), method=method, seed=5, budget=8, batch=2,
                initial_design=DESIGN, initial_observations=initial_y,
                initial_source='saved-observation-fixture', solver_options=options)
    prefix = run_mobo(counted, **args, output=tmp_path/'prefix', stop_after=6)
    assert prefix['charged'] == prefix['completed'] == 6
    assert prefix['reused_initial'] == 4 and prefix['new_attempted'] == len(calls) == 2
    events = [json.loads(x) for x in (tmp_path/'prefix/queries.jsonl').read_text().splitlines()]
    assert events[1]['origin'] == events[2]['origin'] == 'reused'
    assert events[1]['source'] == events[2]['source'] == 'saved-observation-fixture'
    final = resume_mobo(counted, tmp_path/'prefix/checkpoint.json', **common(), output=tmp_path/'final')
    assert final['charged'] == final['completed'] == 8
    assert final['reused_initial'] == 4 and final['new_attempted'] == len(calls) == 4
    state = json.loads((tmp_path/'final/checkpoint.json').read_text())['state']
    np.testing.assert_array_equal(state['x'][:4], physical)
    np.testing.assert_array_equal(state['y'][:4], initial_y)


def test_unified_saved_observations_need_source_and_finite_values(tmp_path):
    for values, source in [(np.ones((4, 2)), None), (np.full((4, 2), np.nan), 'saved')]:
        with pytest.raises(ValueError, match='Saved initial observations'):
            run_mobo(lambda _:pytest.fail('invalid observations queried'), **common(),
                     method='sobol', seed=0, budget=8, batch=2, initial_design=DESIGN,
                     initial_observations=values, initial_source=source, output=tmp_path/'bad')
        assert not (tmp_path/'bad').exists()


def test_upstream_failed_query_is_preserved_and_not_replayed(tmp_path):
    calls = []
    def failing(x):
        calls.extend(x.tolist())
        if len(calls)>4: raise RuntimeError('injected oracle failure')
        return objectives(x)
    with pytest.raises(RuntimeError, match='injected oracle failure'):
        run_mobo(failing, **common(), method='pslmobo', seed=5, budget=8, batch=2,
                 initial_design=DESIGN, solver_options=OPTIONS, output=tmp_path/'failed')
    events = [json.loads(x) for x in (tmp_path/'failed/queries.jsonl').read_text().splitlines()]
    assert [e['event'] for e in events] == ['contract','attempt','success','attempt','failure']
    assert len(calls) == 6
    with pytest.raises(ValueError, match='journal'):
        resume_mobo(failing, tmp_path/'failed/checkpoint.json', **common(), output=tmp_path/'retry')
    assert len(calls) == 6 and not (tmp_path/'retry').exists()


def test_adult_dirhv_explicit_gp_recovery_survives_resume(tmp_path, monkeypatch):
    from libmoon.solver.mobo.surrogate_models import line_search_recovery as recovery

    design = np.array([[.1, .2, .4], [.3, .7, .2], [.6, .4, .8], [.9, .8, .5]])
    contract = dict(identity=recovery.ADULT_ORACLE, bounds=[[0., 0., 0.], [1., 1., 1.]],
                    n_obj=2, reference=[4., 4.])
    args = dict(**contract, method='dirhvego', seed=5, budget=8, batch=2,
                initial_design=design, initial_observations=objectives(design),
                initial_source='saved-adult-shaped-fixture', gp_recovery_policy=recovery.POLICY)
    factory = recovery.adult_psldirhvei_gp
    invocations = []

    def tracked(*args):
        invocations.append(args)
        return factory(*args)

    monkeypatch.setattr(recovery, 'adult_psldirhvei_gp', tracked)
    whole = run_mobo(objectives, **args, output=tmp_path/'whole')
    calls = []

    def observed(x):
        calls.extend(x.tolist())
        return objectives(x)

    run_mobo(observed, **args, output=tmp_path/'prefix', stop_after=6)
    prefix_path = tmp_path/'prefix/checkpoint.json'
    prefix_bytes = prefix_path.read_bytes()
    prefix = json.loads(prefix_bytes)['state']
    assert prefix['config']['gp_recovery_policy'] == recovery.POLICY
    assert [entry['boundary'] for entry in prefix['gp_fits']] == [4]
    assert len(prefix['gp_fits'][0]['objectives']) == 2
    assert any('line_search_recovery.py' in path for path in prefix['runtime']['implementation'])
    final = resume_mobo(observed, prefix_path, **contract, output=tmp_path/'resumed')
    a = json.loads((tmp_path/'whole/checkpoint.json').read_text())['state']
    b = json.loads((tmp_path/'resumed/checkpoint.json').read_text())['state']
    assert final['completed'] == whole['completed'] == 8
    assert final['gp_recovery_policy'] == whole['gp_recovery_policy'] == recovery.POLICY
    assert len(calls) == 4 and final['reused_initial'] == 4
    assert prefix_path.read_bytes() == prefix_bytes
    assert b['config']['gp_recovery_policy'] == recovery.POLICY
    assert [entry['boundary'] for entry in b['gp_fits']] == [4, 6]
    assert len(invocations) == 4
    np.testing.assert_array_equal(a['x'], b['x'])
    np.testing.assert_array_equal(a['y'], b['y'])
    assert whole['primary_hv'] == final['primary_hv']


def test_adult_dirhv_does_not_enable_gp_recovery_without_opt_in(tmp_path):
    from libmoon.solver.mobo.surrogate_models.line_search_recovery import ADULT_ORACLE

    design = np.array([[.1, .2, .4], [.3, .7, .2], [.6, .4, .8], [.9, .8, .5]])
    result = run_mobo(objectives, identity=ADULT_ORACLE, bounds=[[0., 0., 0.], [1., 1., 1.]],
                      n_obj=2, reference=[4., 4.], method='dirhvego', seed=5,
                      budget=6, batch=2, initial_design=design, stop_after=4, output=tmp_path/'default')
    state = json.loads((tmp_path/'default/checkpoint.json').read_text())['state']
    assert 'gp_recovery_policy' not in result and 'gp_recovery_policy' not in state['config']
    assert 'gp_fits' not in state


@pytest.mark.parametrize('method,identity,policy', [
    ('sobol', 'adult.income_error_demographic_parity.logistic_hpo.v1', 'projected_newton_integrated.v1'),
    ('dirhvego', 'different-oracle', 'projected_newton_integrated.v1'),
    ('dirhvego', 'adult.income_error_demographic_parity.logistic_hpo.v1', 'not-a-policy'),
])
def test_gp_recovery_rejects_wrong_contract_before_query(tmp_path, method, identity, policy):
    with pytest.raises(ValueError, match='GP recovery'):
        run_mobo(lambda _: pytest.fail('invalid policy queried'), identity=identity,
                 bounds=[[0., 0., 0.], [1., 1., 1.]], n_obj=2, reference=[4., 4.],
                 method=method, seed=5, budget=8, batch=2,
                 initial_design=np.full((4, 3), .5), gp_recovery_policy=policy,
                 output=tmp_path/'invalid')
    assert not (tmp_path/'invalid').exists()


@pytest.mark.parametrize('method', ['psldirhvei', 'pslmobo'])
def test_inherited_three_objective_query_and_recovery_contract(tmp_path, method):
    def triple(x):
        return np.column_stack((np.sum(x*x, axis=1), np.sum((x-.5)**2, axis=1),
                                np.sum((x+.25)**2, axis=1)))
    physical=np.asarray(BOUNDS[0])+DESIGN*(np.asarray(BOUNDS[1])-np.asarray(BOUNDS[0]))
    arguments=dict(identity='three-objective-inherited-fixture', bounds=BOUNDS, n_obj=3,
                   reference=[20.,20.,20.])
    args=dict(**arguments, method=method, seed=7, budget=8, batch=2,
              initial_design=DESIGN, initial_observations=triple(physical),
              initial_source='saved-three-objective-fixture', solver_options=OPTIONS)
    whole=run_mobo(triple, **args, output=tmp_path/'whole')
    calls=[]
    def counted(x):
        calls.extend(x.tolist())
        return triple(x)
    run_mobo(counted, **args, output=tmp_path/'prefix', stop_after=6)
    assert len(calls)==2
    before=(tmp_path/'prefix/checkpoint.json').read_bytes()
    final=resume_mobo(counted, tmp_path/'prefix/checkpoint.json', **arguments,
                      output=tmp_path/'resumed')
    a=json.loads((tmp_path/'whole/checkpoint.json').read_text())['state']
    b=json.loads((tmp_path/'resumed/checkpoint.json').read_text())['state']
    assert len(calls)==final['new_attempted']==4
    assert final['completed']==final['charged']==8 and final['reused_initial']==4
    assert final['remaining']==final['failed']==0
    np.testing.assert_array_equal(a['x'],b['x'])
    np.testing.assert_array_equal(a['y'],b['y'])
    assert np.isfinite(b['y']).all() and np.asarray(b['y']).shape==(8,3)
    assert whole['primary_hv']==final['primary_hv']
    assert final['primary_hv']==pytest.approx(compute_hv(np.asarray(b['y']),ref_point=[20.]*3))
    assert set(b['hv'])=={'1.0','1.2','requested'}
    assert (tmp_path/'prefix/checkpoint.json').read_bytes()==before
    resume_mobo(lambda _:pytest.fail('Completed checkpoint queried'),
                tmp_path/'resumed/checkpoint.json', **arguments, output=tmp_path/'complete-copy')
