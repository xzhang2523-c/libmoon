"""Retained solver APIs must execute finite real updates, not merely import."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from libmoon.problem.synthetic.mop import BaseMOP
from libmoon.solver.moea.moead import MOEAD


class TwoQuadratics(BaseMOP):
    def __init__(self):
        super().__init__(2, 2, np.zeros(2), np.ones(2))
        self.calls = 0

    def _evaluate_numpy(self, x):
        self.calls += len(x)
        return np.column_stack((np.square(x).sum(1), np.square(x-1).sum(1)))


@pytest.mark.parametrize('crossover', ['sbx', 'de'])
@pytest.mark.parametrize('constructor_problem', [False, True])
def test_legacy_moead_real_generations_keep_values_bounds_and_query_counts(crossover, constructor_problem):
    problem = TwoQuadratics()
    solver = MOEAD(mop=problem if constructor_problem else None, n_neighbors=3)
    solver.setup(mop=None if constructor_problem else problem,
                 args=SimpleNamespace(crossover=crossover), max_gen=2, pop_size=4)
    initial_ideal = solver.z_star.copy()
    solver.solve()
    x, y = solver.solution_pop
    assert x.shape == y.shape == (4, 2)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert (x >= 0).all() and (x <= 1).all()
    np.testing.assert_array_equal(y, np.column_stack((np.square(x).sum(1), np.square(x-1).sum(1))))
    assert solver.gen == solver.termina.gen == 2
    assert solver.termina.nfe == solver.mop.calls == 12
    assert (solver.z_star <= initial_ideal).all()
    archive_x, archive_y = solver.solution_ep
    np.testing.assert_array_equal(archive_y, np.column_stack((np.square(archive_x).sum(1), np.square(archive_x-1).sum(1))))
    assert not any(np.all(a <= b) and np.any(a < b) for i, a in enumerate(archive_y) for j, b in enumerate(archive_y) if i != j)


def test_legacy_moead_pfl_fits_true_population_and_adjusts_spacing():
    from libmoon.solver.moea.moead_pfl import MOEAD_PFL
    from libmoon.util.prefs import pref2angle
    problem = TwoQuadratics()
    solver = MOEAD_PFL(mop=problem, n_neighbors=3)
    solver.setup(args=SimpleNamespace(crossover='sbx', n_pfl_update=1), max_gen=1, pop_size=4)
    angles = torch.as_tensor(pref2angle(solver.ref_vec), dtype=torch.float32).reshape(-1, 1)
    values = torch.as_tensor(solver.pop.F, dtype=torch.float32)
    with torch.no_grad():
        before = torch.nn.functional.mse_loss(solver.pfl_model(angles), values).item()
    solver.pfl_update()
    with torch.no_grad():
        after = torch.nn.functional.mse_loss(solver.pfl_model(angles), values).item()
    assert np.isfinite(after) and after < before

    class ExactFront(torch.nn.Module):
        def forward(self, x):
            return torch.cat((x, 2*x), dim=1)
    solver.pfl_model = ExactFront()
    angles = np.array([.2, .25, .9, 1.3])
    solver.ref_vec = np.column_stack((np.cos(angles), np.sin(angles)))
    old = solver.ref_vec.copy()
    predicted = np.column_stack((angles, 2*angles))
    initial_spacing = min(np.linalg.norm(a-b) for i, a in enumerate(predicted) for b in predicted[i+1:])
    returned = solver.pref_adjust()
    np.testing.assert_array_equal(returned, old)
    updated_angles = np.arctan2(solver.ref_vec[:,1], solver.ref_vec[:,0])
    updated = np.column_stack((updated_angles, 2*updated_angles))
    final_spacing = min(np.linalg.norm(a-b) for i, a in enumerate(updated) for b in updated[i+1:])
    assert final_spacing > initial_spacing
    assert (updated_angles >= 1e-3-1e-6).all() and (updated_angles <= np.pi/2-1e-3+1e-6).all()
    np.testing.assert_allclose(np.linalg.norm(solver.ref_vec, axis=1), 1., atol=1e-6)


def test_legacy_moead_pfl_full_generation_uses_updated_neighbors():
    from scipy.spatial.distance import cdist
    from libmoon.solver.moea.moead_pfl import MOEAD_PFL
    solver = MOEAD_PFL(mop=TwoQuadratics(), n_neighbors=3)
    solver.setup(args=SimpleNamespace(crossover='de', n_pfl_update=1), max_gen=1, pop_size=4)
    solver.step()
    assert solver.gen == 1 and solver.termina.nfe == solver.mop.calls == 8
    np.testing.assert_array_equal(solver.neighbors, np.argsort(cdist(solver.ref_vec, solver.ref_vec), axis=1)[:, :3])
    x, y = solver.solution_pop
    np.testing.assert_allclose(y, np.column_stack((np.square(x).sum(1), np.square(x-1).sum(1))), rtol=0, atol=0)


@pytest.mark.parametrize('method', ['agg', 'mgda', 'epo', 'pmgda', 'gradhv'])
def test_legacy_multimnist_explicit_train_fixture_real_update_and_no_implicit_test(method):
    from libmoon.problem.mtl.mnist import MultiMnistProblem
    generator = torch.Generator().manual_seed(4)
    dataset = [dict(data=torch.rand(1, 36, 36, generator=generator),
                    labels_l=torch.tensor(i), labels_r=torch.tensor(i+1)) for i in range(3)]
    args = SimpleNamespace(solver=method, agg_mtd='ls', n_prob=2, batch_size=2,
                           lr=.001, num_epoch=1, device='cpu', shuffle=False, ref_point=[5., 5.])
    problem = MultiMnistProblem(args, np.array([[.4, .6], [.6, .4]]), dataset=dataset)
    assert problem.dataset_test is None and problem.loader_test is None
    initial = [[p.clone() for p in model.parameters()] for model in problem.model_arr]
    realized = [[] for _ in problem.model_arr]
    for index, model in enumerate(problem.model_arr):
        def capture(module, inputs, outputs, index=index):
            batch = inputs[0]
            realized[index].append(torch.stack([
                torch.nn.functional.cross_entropy(outputs['logits_l'].detach(), batch['labels_l'], reduction='sum'),
                torch.nn.functional.cross_entropy(outputs['logits_r'].detach(), batch['labels_r'], reduction='sum')]))
        model.register_forward_hook(capture)
    history = np.asarray(problem.optimize())
    assert history.shape == (1, 2, 2) and np.isfinite(history).all()
    expected = torch.stack([torch.stack(batches).sum(0) / len(dataset) for batches in realized]).numpy()
    np.testing.assert_allclose(history[0], expected, rtol=0, atol=2e-7)
    for before, model in zip(initial, problem.model_arr):
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
