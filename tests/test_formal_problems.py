"""Problem identity and independent objective/gradient checks; no training runs."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pymoo.problems import get_problem as pymoo_problem

from scripts.formal_metrics import reference_front
from scripts.formal_problems import make_problem, independent_objectives


ROOT = Path(__file__).resolve().parents[1]
TASKS = json.loads((ROOT / 'docs/evaluation_protocol.json').read_text())['synthetic']['evaluation_tasks']


@pytest.mark.parametrize('task', TASKS, ids=lambda t: t['id'])
def test_final_tasks_match_numpy_torch_and_independent_formulas(task):
    problem = make_problem(task)
    assert (problem.n_var, problem.n_obj) == (task['n_var'], 2)
    # Dedicated arithmetic fixture, not an optimization/evaluation seed.
    x = np.random.default_rng(73).uniform(.1, .9, (8, task['n_var']))
    if task['name'] == 'VLMOP2':
        x = 2*x - 1
    expected = independent_objectives(task, x)
    np.testing.assert_allclose(problem.evaluate(x), expected, rtol=1e-12, atol=1e-13)
    value = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    result = problem.evaluate(value)
    np.testing.assert_allclose(result.detach().numpy(), expected, rtol=1e-12, atol=1e-13)
    # External definitions cover ZDT1/2 and DTLZ2. VLMOP2 uses the explicit
    # dimension-dependent analytic formula in synthetic_suite.
    if task['name'] != 'VLMOP2':
        options = dict(n_var=task['n_var'])
        if task['name'] == 'DTLZ2':
            options['n_obj'] = 2
        external = pymoo_problem(task['name'].lower(), **options)
        np.testing.assert_allclose(external.evaluate(x), expected, rtol=1e-12, atol=1e-13)
    # Check both objective Jacobians against central differences of the
    # independent formula, including every DTLZ tail coordinate.
    step = 1e-6
    for objective in range(2):
        gradient = torch.autograd.grad(result[:, objective].sum(), value, retain_graph=True)[0].numpy()
        finite = np.zeros_like(x)
        for column in range(task['n_var']):
            offset = np.zeros_like(x)
            offset[:, column] = step
            finite[:, column] = (independent_objectives(task, x+offset)[:, objective]
                                 - independent_objectives(task, x-offset)[:, objective]) / (2*step)
        np.testing.assert_allclose(gradient, finite, rtol=1e-6, atol=2e-9)


@pytest.mark.parametrize('task', TASKS, ids=lambda t: t['id'])
def test_final_task_reference_front_is_attained(task):
    t = np.linspace(0, 1, 101)
    x = np.zeros((len(t), task['n_var']))
    if task['name'] == 'DTLZ2':
        x[:, 1:] = .5
        x[:, 0] = t
    elif task['name'] == 'VLMOP2':
        x[:] = ((2*t-1) / np.sqrt(task['n_var']))[:, None]
    else:
        x[:, 0] = t
    np.testing.assert_allclose(make_problem(task).evaluate(x), reference_front(task['name'], len(t)), atol=1e-14)


@pytest.mark.parametrize('change', [dict(n_obj=3), dict(n_obj=True), dict(n_var=1), dict(name='DTLZ3'), dict(hv_ref=[1.1])])
def test_protocol_mismatches_are_rejected(change):
    task = dict(TASKS[-1], **change)
    with pytest.raises(ValueError):
        make_problem(task)
    with pytest.raises(ValueError):
        independent_objectives(task, np.zeros((2, 10)))


def test_independent_formula_rejects_dimension_and_nonfinite_inputs():
    task = TASKS[-1]
    for x in [np.zeros((2, 9)), np.zeros(10), np.full((2, 10), np.nan)]:
        with pytest.raises(ValueError, match='matrix'):
            independent_objectives(task, x)
