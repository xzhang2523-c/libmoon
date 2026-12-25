"""Metric and selection contracts for the new many-objective runner."""
import copy
import itertools
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from pymoo.problems import get_problem
from scripts.many_objective_worker import quality, make_problem, select_rates

P = json.loads((Path(__file__).resolve().parents[1]/'docs/many_objective_protocol.json').read_text())


@pytest.mark.parametrize('task', P['tasks'])
def test_problem_oracle(task):
    x = np.random.default_rng(800).uniform(.05, .95, (32, task['variables']))
    actual = make_problem(task).evaluate(torch.tensor(x, dtype=torch.float64)).numpy()
    expected = get_problem(task['problem'], n_var=task['variables'], n_obj=task['objectives']).evaluate(x)
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize('m', [3, 5])
def test_hv_analytic_union(m):
    task = next(t for t in P['tasks'] if t['id'] == f'dtlz2-m{m}')
    a, b = np.full(m, .2), np.full(m, .4)
    a[0], b[0] = .6, .1
    y = np.array([a, b])
    ref = np.full(m, 1.1)
    expected = np.prod(ref-a)+np.prod(ref-b)-np.prod(ref-np.maximum(a,b))
    result = quality(np.full((2, task['variables']), .5), y, task, y, 'ls', None)
    assert result['hv'] == pytest.approx(expected, abs=1e-12)
    assert result['igd_plus'] == 0


def records():
    d = P['development']
    return [dict(task=t, method=m, learning_rate=lr, seed=s, phase='development',
                 protocol_sha256='unit-test-only', status='completed', metrics=dict(hv=1., igd_plus=.2))
            for t, m, lr, s in itertools.product(d['tasks'], d['methods'], d['learning_rates'], d['seeds'])]


def test_selection_ties_and_failures():
    rows = records()
    assert select_rates(rows, P)['mgda']['3']['learning_rate'] == .001
    for row in rows:
        if row['method'] == 'mgda':
            row['status'] = 'algorithm_error'
    assert select_rates(rows, P)['mgda']['3']['status'] == 'development_failed'


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'digest', 'nan', 'final'])
def test_selection_rejects_bad_evidence(mutation):
    rows = copy.deepcopy(records())
    if mutation == 'missing': rows.pop()
    if mutation == 'duplicate': rows.append(rows[0])
    if mutation == 'digest': rows[0]['protocol_sha256'] = 'other'
    if mutation == 'nan': rows[0]['metrics']['hv'] = float('nan')
    if mutation == 'final': rows[0]['seed'] = 410
    with pytest.raises(ValueError):
        select_rates(rows, P)
