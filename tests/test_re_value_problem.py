"""External-source batches retain bounds, objective order and caller inputs."""
import numpy as np
import pytest

from libmoon.problem.engineering.re_suite import REValueProblem


@pytest.fixture
def external_source(tmp_path):
    # An inert interface fixture, not a redistributed engineering formula.
    path = tmp_path / 're_fixture.py'
    path.write_text('''
import numpy as np
class RE34:
    n_variables = 5
    n_objectives = 3
    n_constraints = n_original_constraints = 0
    lbound = np.ones(5)
    ubound = np.full(5, 3.)
    def evaluate(self, x):
        result = np.array([x.sum(), x[1], -x[-1]])
        x[:] = -999  # Mutation by a backend must not corrupt caller inputs.
        return result
RE21 = RE37 = RE34
''', encoding='utf-8')
    return path


@pytest.mark.parametrize('name', ['RE21', 'RE34', 'RE37'])
def test_external_problem_preserves_physical_values_and_inputs(external_source, name):
    problem = REValueProblem(external_source, name)
    x = np.array([[1., 2., 3., 2., 1.], [3., 3., 3., 3., 3.]])
    original = x.copy()
    np.testing.assert_array_equal(problem.evaluate(x), [[9., 2., -1.], [15., 3., -3.]])
    np.testing.assert_array_equal(x, original)
    assert (problem.n_var, problem.n_obj) == (5, 3)
    assert problem.identity.startswith('external_re_suite.' + name + '.')


@pytest.mark.parametrize('bad', [np.zeros((1, 5)), np.full((1, 5), np.nan), np.ones((1, 4))])
def test_re34_rejects_invalid_physical_inputs(external_source, bad):
    with pytest.raises(ValueError):
        REValueProblem(external_source, 'RE34').evaluate(bad)


def test_re34_does_not_silently_accept_constraint_penalty(external_source):
    text = external_source.read_text(encoding='utf-8')
    external_source.write_text(text.replace('n_original_constraints = 0', 'n_original_constraints = 1'), encoding='utf-8')
    with pytest.raises(ValueError, match='bound-only'):
        REValueProblem(external_source, 'RE34')
