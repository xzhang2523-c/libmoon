"""Staged public-solver integration checks against the installed candidate."""
import numpy as np
import pytest
import torch
from pymoo.problems import get_problem

from libmoon.problem.synthetic.dtlz import DTLZ2
from libmoon.solver.gradient.methods.base_solver import GradAggSolver
from libmoon.solver.gradient.methods.epo_solver import EPOSolver
from libmoon.solver.gradient.methods.mgda_solver import MGDAUBSolver
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver


@pytest.mark.parametrize('method', ['LS', 'Tche', 'MGDA', 'EPO', 'PMGDA'])
@pytest.mark.parametrize('objectives', [3, 5])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_public_solver_preserves_complete_result_contract(method, objectives, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    variables = objectives + 4
    rng = np.random.default_rng(918)
    initial = torch.tensor(rng.uniform(.2, .8, (3, variables)), dtype=torch.float64, device=device)
    weights = torch.tensor(rng.dirichlet(np.full(objectives, 2.), 3), dtype=torch.float64, device=device)
    original_x, original_w = initial.clone(), weights.clone()
    problem = DTLZ2(n_var=variables, n_obj=objectives)
    kwargs = dict(problem=problem, prefs=weights, n_epoch=4, tol=None,
                  step_size=.005, hv_ref=np.full(objectives, 3.))
    if method in ('LS', 'Tche'):
        solver = GradAggSolver(**kwargs, agg_name=method)
    else:
        solver = {'MGDA': MGDAUBSolver, 'EPO': EPOSolver, 'PMGDA': PMGDASolver}[method](**kwargs)
    recorded = solver.solve(initial)
    # Disabling diagnostic recording must not alter the actual trajectory.
    solver.record_history = False
    unrecorded = solver.solve(initial)
    assert recorded['n_iter'] == unrecorded['n_iter'] == 4
    assert recorded['stop_reason'] == unrecorded['stop_reason'] == 'max_epochs'
    assert len(recorded['y_history']) == len(recorded['hv_history']) == 4
    assert unrecorded['y_history'] == unrecorded['hv_history'] == []
    assert np.isfinite(recorded['hv_history']).all()
    assert recorded['x'].shape == (3, variables) and recorded['y'].shape == (3, objectives)
    assert np.all((recorded['x'] >= 0.) & (recorded['x'] <= 1.))
    np.testing.assert_allclose(recorded['x'], unrecorded['x'], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(recorded['y'], unrecorded['y'], rtol=1e-10, atol=1e-10)
    reference = get_problem('dtlz2', n_var=variables, n_obj=objectives)
    np.testing.assert_allclose(recorded['y'], reference.evaluate(recorded['x']), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(recorded['y_history'][0], reference.evaluate(initial.cpu().numpy()), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(initial, original_x, rtol=0, atol=0)
    torch.testing.assert_close(weights, original_w, rtol=0, atol=0)
