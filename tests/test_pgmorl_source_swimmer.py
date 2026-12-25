"""Source Swimmer PPO update, complete state recovery and CPU evaluation."""
import copy
import importlib.util

import numpy as np
import pytest
import torch

from libmoon.solver.morl.pgmorl_ppo import PGMorlPPO, evaluate_policy


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec('mujoco') is None or importlib.util.find_spec('gymnasium') is None,
    reason='optional morl extra')
TIMINGS = {'sampling_seconds', 'environment_seconds',
           'rollout_inference_and_bookkeeping_seconds', 'advantage_seconds', 'optimization_seconds'}


def same(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    else:
        assert a == b


def test_source_swimmer_complete_state_recovery_and_policy_reload(tmp_path):
    trainer = PGMorlPPO('MO-Swimmer-v2', [.5, .5], 260, transition_budget=64,
                       n_envs=2, rollout_steps=16, ppo_epochs=1, minibatch_size=32)
    resumed = None
    try:
        assert trainer.model_spec['observation_dimension'] == 8
        assert trainer.n_obj == 2
        assert len(trainer.model_spec['action_low']) == 2
        original = copy.deepcopy(trainer.model.state_dict())
        trainer.update()
        assert any(not torch.equal(v, original[k]) for k, v in trainer.model.state_dict().items())
        checkpoint = trainer.save(tmp_path / 'boundary.pt')
        resumed = PGMorlPPO.load(checkpoint)
        same(trainer.state_dict(), resumed.state_dict())
        trainer.update()
        resumed.update()
        states = [copy.deepcopy(t.state_dict()) for t in (trainer, resumed)]
        for state in states:
            for row in state['history']:
                for key in TIMINGS:
                    row.pop(key)
        same(*states)
        assert trainer.transitions == 64 and trainer.updates == 2
        with pytest.raises(ValueError, match='budget exhausted'):
            trainer.update()
        policy = trainer.export_policy(tmp_path / 'policy.pt')
        first = evaluate_policy(policy, episodes=1, reset_seed=520260, action_seed=530260)
        repeat = evaluate_policy(policy, episodes=1, reset_seed=520260, action_seed=530260)
        assert first == repeat
        assert first['training_updates'] == 0
        assert first['inference_reload']['status'] == 'passed_inference_probes'
        assert np.isfinite(first['episode_vector_returns']).all()
    finally:
        trainer.close()
        if resumed is not None:
            resumed.close()
