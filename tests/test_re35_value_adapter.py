"""RE35 remains a supplied, rounded seven-variable, three-value definition."""
import numpy as np
import pytest
from libmoon.problem.engineering import REValueProblem


@pytest.fixture
def source(tmp_path):
    p=tmp_path/'provided.py'
    p.write_text('''import numpy as np
class RE35:
    n_variables=7
    n_objectives=3
    n_constraints=0
    n_original_constraints=11
    lbound=np.zeros(7)
    ubound=np.ones(7)*30
    def evaluate(self,x):
        rounded=np.round(x[2])
        return np.array([x[0]+rounded,x[1],np.maximum(11-rounded,0.)])
''')
    return p


def test_original_rounding_and_folded_objective_are_not_relaxed(source):
    problem=REValueProblem(source,'RE35')
    x=np.array([[1.,2.,10.49,0,0,0,0],[1.,2.,10.51,0,0,0,0]])
    np.testing.assert_array_equal(problem.evaluate(x),[[11.,2.,1.],[12.,2.,0.]])
    assert problem.original_constraints==11 and problem.rounded_variables==(2,)
    assert problem.constraint_contract=='author_third_objective_sum_of_11_violations'
    with pytest.raises(ValueError,match='outside'):problem.evaluate(x+31)


def test_unsupported_constraint_contract_is_rejected(source):
    source.write_text(source.read_text().replace('n_original_constraints=11','n_original_constraints=0'))
    with pytest.raises(ValueError,match='constraint'):REValueProblem(source,'RE35')
