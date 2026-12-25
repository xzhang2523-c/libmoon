"""Contracts needed for the optional multi-policy MORL integrations."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

gym = pytest.importorskip('gymnasium')
pytest.importorskip('morl_baselines')
pytest.importorskip('mo_gymnasium')

from morl_baselines.common.pareto import ParetoArchive
from libmoon.solver.morl.morl_baselines_adapter import (
    CompactMORLDArchive, CountedEnv, InteractionLedger, pooled_observation_stats,
    register_libmoon_tasks,
)


def test_interactions_are_separated_by_phase():
    ledger = InteractionLedger()
    envs = [CountedEnv(gym.make('CartPole-v1'), ledger, phase)
            for phase in ('training', 'selection', 'final_evaluation')]
    for env in envs:
        env.reset(seed=0)
    envs[0].step(0)
    envs[0].step(0)
    envs[1].step(0)
    envs[2].step(0)
    assert ledger.snapshot() == {'training_interactions': 2, 'selection_interactions': 1,
                                 'final_evaluation_interactions': 1, 'total_interactions': 4}
    for env in envs:
        env.close()


def test_compact_archive_matches_upstream_front_and_copies_actor():
    original, compact = ParetoArchive(), CompactMORLDArchive()
    values = [[1., 1.], [2., 0.], [0., 2.], [.5, .5], [1., 1.]]
    actors = []
    for i, v in enumerate(values):
        actor = torch.nn.Linear(1, 1)
        with torch.no_grad():
            actor.weight.fill_(i)
        actors.append(actor)
        candidate = SimpleNamespace(id=i, weights=np.asarray([.5, .5]),
                                    wrapped=SimpleNamespace(actor=actor))
        original.add(candidate, np.asarray(v))
        compact.add(candidate, np.asarray(v))
    assert [tuple(x) for x in compact.evaluations] == [tuple(x) for x in original.evaluations]
    with torch.no_grad():
        actors[0].weight.fill_(999)
    assert compact.individuals[0]['actor'].weight.item() == 0


def test_pooled_observation_stats_include_between_environment_variance():
    envs = [gym.wrappers.NormalizeObservation(gym.make('CartPole-v1')) for _ in range(2)]
    for env, mean, variance, count in zip(envs, [1., 3.], [4., 16.], [2., 6.]):
        env.obs_rms.mean = np.full(4, mean)
        env.obs_rms.var = np.full(4, variance)
        env.obs_rms.count = count
    actual = pooled_observation_stats(SimpleNamespace(envs=envs))
    np.testing.assert_allclose(actual['mean'], np.full(4, 2.5))
    np.testing.assert_allclose(actual['variance'], np.full(4, 13.75))
    for env in envs:
        env.close()


@pytest.mark.parametrize('task', ['MO-HalfCheetah-v2','MO-Hopper-v3','MO-Walker2d-v2',
                                  'MO-Ant-v2','MO-Hopper-v2','MO-Swimmer-v2','MO-Humanoid-v2'])
def test_registered_route_preserves_reward_and_step_accounting(task):
    from libmoon.problem.morl.pgmorl import make_pgmorl, environment_contract
    from libmoon.solver.morl.capql_baselines import PREFERENCES, TRAINING_BUDGETS
    ledger = InteractionLedger()
    names = register_libmoon_tasks(ledger)
    wrapped = gym.make(names[task])
    direct = make_pgmorl(task)
    try:
        x, _ = wrapped.reset(seed=7)
        expected, _ = direct.reset(seed=7)
        np.testing.assert_array_equal(x, expected)
        action = np.zeros(direct.action_space.shape, dtype=np.float32)
        actual = wrapped.step(action)
        expected = direct.step(action)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        assert actual[1].shape == (len(environment_contract(task)['objectives']),) and ledger.training == 1
        assert len(PREFERENCES[task]) == (7 if task == 'MO-Hopper-v3' else 5)
        assert TRAINING_BUDGETS[task] == (7_340_032 if task == 'MO-Hopper-v3' else 5_242_880)
    finally:
        wrapped.close()
        direct.close()


@pytest.mark.parametrize('task', ['MO-Ant-v2','MO-Humanoid-v2'])
def test_capql_reward_position_cache_preserves_next_transition(task, tmp_path):
    from libmoon.solver.morl.capql_baselines import CAPQLTraining
    trainer=CAPQLTraining(task,17,'cpu')
    loaded=None
    try:
        for _ in range(12):
            trainer.step()
        checkpoint=tmp_path/'boundary.pt'
        trainer.save(checkpoint)
        trainer.step()
        expected=trainer.state_dict()
        loaded=CAPQLTraining.load(checkpoint,device='cpu')
        loaded.step()
        actual=loaded.state_dict()
        for key in ['obs','mujoco_integration']:
            torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0)
        for key in expected['reward_cache']:
            torch.testing.assert_close(actual['reward_cache'][key],expected['reward_cache'][key],rtol=0,atol=0)
        for x,y in zip(actual['replay'],expected['replay']):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
        missing=torch.load(checkpoint,weights_only=True)
        missing.pop('reward_cache')
        torch.save(missing,checkpoint)
        with pytest.raises(ValueError,match='reward position cache'):
            CAPQLTraining.load(checkpoint,device='cpu')
    finally:
        trainer.close()
        if loaded is not None:
            loaded.close()
