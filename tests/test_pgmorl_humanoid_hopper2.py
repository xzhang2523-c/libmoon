"""New task routes: cached reward inputs, exact recovery and reset identity."""
import copy
import importlib.util

import numpy as np
import pytest
import torch

from libmoon.solver.morl.pgmorl_ppo import PGMorlPPO, evaluate_policy


TIMINGS = {'sampling_seconds', 'environment_seconds',
           'rollout_inference_and_bookkeeping_seconds', 'advantage_seconds', 'optimization_seconds'}
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec('mujoco') is None or importlib.util.find_spec('gymnasium') is None,
    reason='optional morl extra')


def numerical_state(state):
    state = copy.deepcopy(state)
    for row in state['history']:
        for key in TIMINGS:
            row.pop(key)
    return state


def assert_same(a, b, path='state'):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            assert_same(a[key], b[key], path + '.' + str(key))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (first, second) in enumerate(zip(a, b)):
            assert_same(first, second, path + '.' + str(i))
    else:
        assert a == b, path


@pytest.mark.parametrize('environment,obs,act,deterministic', [
    ('MO-Hopper-v2', 11, 3, True), ('MO-Humanoid-v2', 376, 17, False)])
def test_new_route_full_restore_and_independent_evaluation(tmp_path, environment, obs, act, deterministic):
    trainer = PGMorlPPO(environment, [.5, .5], 250, transition_budget=64,
                       n_envs=2, rollout_steps=16, ppo_epochs=1, minibatch_size=32)
    restored = None
    try:
        assert trainer.model_spec['observation_dimension'] == obs
        assert len(trainer.model_spec['action_low']) == act
        assert trainer.n_obj == 2
        initial = {key:value.clone() for key, value in trainer.model.state_dict().items()}
        trainer.update()
        assert any(not torch.equal(value, initial[key]) for key, value in trainer.model.state_dict().items())
        checkpoint = trainer.save(tmp_path / 'prefix.pt')
        restored = PGMorlPPO.load(checkpoint)
        assert_same(trainer.state_dict(), restored.state_dict())
        if not deterministic:
            np.testing.assert_array_equal(trainer.envs[0].unwrapped.data.xipos,
                                          restored.envs[0].unwrapped.data.xipos)
        trainer.update()
        restored.update()
        assert_same(numerical_state(trainer.state_dict()), numerical_state(restored.state_dict()))
        assert trainer.transitions == 64 and trainer.updates == 2 and trainer.optimizer_steps == 2
        with pytest.raises(ValueError, match='budget exhausted'):
            trainer.update()
        policy = trainer.export_policy(tmp_path / 'policy.pt')
        result = evaluate_policy(policy, episodes=1, reset_seed=520250, action_seed=530250)
        repeat = evaluate_policy(policy, episodes=1, reset_seed=520250, action_seed=530250)
        assert result == repeat
        assert result['reset_is_deterministic'] is deterministic
        assert result['training_updates'] == 0 and result['training_transitions'] == 64
        assert result['inference_reload']['status'] == 'passed_inference_probes'
        assert np.isfinite(result['episode_vector_returns']).all()
    finally:
        trainer.close()
        if restored is not None:
            restored.close()


def test_humanoid_seeded_reset_is_stochastic():
    from libmoon.problem.morl.pgmorl import make_pgmorl
    env = make_pgmorl('MO-Humanoid-v2')
    try:
        first = env.reset(seed=250)[0]
        second = env.reset(seed=251)[0]
        repeat = env.reset(seed=250)[0]
        np.testing.assert_array_equal(first, repeat)
        assert not np.array_equal(first, second)
    finally:
        env.close()
