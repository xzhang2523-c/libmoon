"""Prevent incomplete/contaminated development evidence from choosing final jobs."""
import copy
import itertools
import json
from pathlib import Path

import pytest

from scripts.formal_metrics import select_development
from scripts.prepare_formal_evaluation import build_plan, digest


def fixture():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root/'docs/evaluation_protocol.json').read_text())['synthetic']
    protocol = dict(phase='development', status='frozen', synthetic=config,
                    all_previously_used_seeds=[0, 1, 2, 3, 4, 7])
    records = [dict(phase='development', protocol_digest=digest(protocol), task=task['id'],
                    method=method['id'], seed=seed, learning_rate=rate, status='completed',
                    metrics=dict(hv=.5, igd_plus=.1))
               for task, method, seed, rate in itertools.product(config['development_tasks'], config['methods'],
                                                                 config['development_seeds'], config['learning_rates'])]
    return protocol, records


def select(protocol, records):
    return select_development(records, protocol['synthetic'], digest(protocol))


def test_complete_grid_prepares_exact_final_jobs_without_execution():
    protocol, records = fixture()
    plan = build_plan(protocol, records, select(protocol, records))
    assert plan['expected_jobs'] == plan['executable_jobs'] == 240
    assert not plan['evaluation_seeds_executed']
    assert len({j['job_id'] for j in plan['jobs']}) == 240
    native = [j for j in plan['jobs'] if j['method'] != 'nsga2']
    external = [j for j in plan['jobs'] if j['method'] == 'nsga2']
    assert len(native) == 200 and len(external) == 40
    assert {j['learning_rate'] for j in native} == {.001}
    assert {j['device'] for j in native} == {'cuda'}
    assert all(j['learning_rate'] is None and j['device']=='cpu' for j in external)
    assert {j['objective_point_budget'] for j in plan['jobs']} == {16016}
    assert {j['seed'] for j in plan['jobs']} == set(range(100, 110))


def test_partial_and_modified_selection_refuse_preparation():
    protocol, records = fixture()
    selection = select(protocol, records)
    with pytest.raises(ValueError, match='incomplete'):
        build_plan(protocol, records[:-1], selection)
    changed = copy.deepcopy(selection)
    changed['methods']['ls']['learning_rate'] = .003
    with pytest.raises(ValueError, match='does not match'):
        build_plan(protocol, records, changed)


def test_development_failure_remains_explicit_not_silently_dropped():
    protocol, records = fixture()
    for record in records:
        if record['method'] == 'epo':
            record['status'] = 'algorithm_error'
    plan = build_plan(protocol, records, select(protocol, records))
    assert plan['expected_jobs'] == 240
    assert plan['development_failed_jobs'] == 40
    assert plan['executable_jobs'] == 200
    epo = [j for j in plan['jobs'] if j['method']=='epo']
    assert all(j['learning_rate'] is None and j['status']=='development_failed' for j in epo)


@pytest.mark.parametrize('seeds', [[100, 100], [10, 100], [7, 100]])
def test_evaluation_seed_reuse_rejected(seeds):
    protocol, records = fixture()
    protocol['synthetic']['evaluation_seeds'] = seeds
    for record in records:
        record['protocol_digest'] = digest(protocol)
    with pytest.raises(ValueError, match='seeds'):
        build_plan(protocol, records, select(protocol, records))


def test_final_dtlz_objective_mismatch_rejected():
    protocol, records = fixture()
    protocol['synthetic']['evaluation_tasks'][-1]['n_obj'] = 3
    for record in records:
        record['protocol_digest'] = digest(protocol)
    with pytest.raises(ValueError, match='two objectives'):
        build_plan(protocol, records, select(protocol, records))
