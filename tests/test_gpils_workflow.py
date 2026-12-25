"""Optional GPI-LS integration: real environment, non-PER update and recovery."""
import copy
import json
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

pytest.importorskip('cdd')
pytest.importorskip('morl_baselines')

from libmoon.solver.morl.gpils_workflow import GPILSPredictor, GPILSTraining


def _exact(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_exact(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(_exact(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def test_real_gpils_nonper_boundary_and_counted_evaluation(tmp_path):
    torch.set_num_threads(1)
    t = GPILSTraining('MO-Hopper-v3', 0, timesteps_per_iteration=16,
                      selection_episodes=1, net_arch=(16, 16), buffer_size=64,
                      batch_size=4, learning_starts=4, gradient_updates=1, per=False)
    resumed = predictor = None
    try:
        original = {k: v.clone() for k, v in t.agent.policy.state_dict().items()}
        t.run_iteration()
        assert t.ledger.training == 16 and t.agent._n_updates > 0
        assert any(not torch.equal(original[k], v) for k, v in t.agent.policy.state_dict().items())
        checkpoint = tmp_path / 'iteration.pt'
        t.save(checkpoint)
        saved = t.state_dict()
        t.run_iteration()
        continued = t.state_dict()
        resumed = GPILSTraining.load(checkpoint)
        assert _exact(saved, resumed.state_dict())
        resumed.run_iteration()
        assert _exact(continued, resumed.state_dict())
        previous = resumed.state_dict()
        result = resumed.evaluate([[1 / 3, 1 / 3, 1 / 3]], episodes=1)
        assert result['deterministic_policy'] and result['final_evaluation_interactions'] > 0
        assert result['use_gpi'] is True and result['action_mode'] == 'gpi_support'
        assert result['final_evaluation_interactions'] == result['preferences'][0]['episodes'][0]['length']
        current = resumed.state_dict()
        assert current['ledger']['final_evaluation_interactions'] == result['final_evaluation_interactions']
        assert _exact({k: v for k, v in previous.items() if k != 'ledger'},
                      {k: v for k, v in current.items() if k != 'ledger'})
        predictor = GPILSPredictor(checkpoint)
        obs, _ = predictor.env.reset(seed=123)
        assert np.isfinite(predictor.action(obs, [1 / 3] * 3, use_gpi=True)).all()
        assert predictor.agent.use_gpi is True
        assert np.isfinite(predictor.action(obs, [1 / 3] * 3)).all()
        assert predictor.agent.use_gpi is False
        conditional = resumed.evaluate([[1 / 3, 1 / 3, 1 / 3]], episodes=1, use_gpi=False)
        assert conditional['use_gpi'] is False and conditional['action_mode'] == 'conditional_actor'
        with pytest.raises(ValueError):
            predictor.action(obs, [1., 1., 0.])
    finally:
        t.close()
        if resumed is not None:
            resumed.close()
        if predictor is not None:
            predictor.close()


def test_per_matches_native_outer_iteration_and_fresh_process_recovery(tmp_path, monkeypatch):
    """Exercise the unmodified published PER learner and complete PER state."""
    from libmoon.problem.morl.pgmorl import make_pgmorl
    from libmoon.solver.morl.morl_baselines_adapter import CountedEnv, InteractionLedger
    import morl_baselines.multi_policy.gpi_pd.gpi_pd_continuous_action as native
    from morl_baselines.multi_policy.linear_support.linear_support import LinearSupport

    config = dict(net_arch=(16, 16), buffer_size=64, batch_size=4,
                  learning_starts=4, gradient_updates=1, per=True)
    trainer = GPILSTraining('MO-Hopper-v3', 8, timesteps_per_iteration=16,
                           selection_episodes=1, **config)
    direct_env = selection_env = resumed = None
    try:
        initial = copy.deepcopy(trainer.agent.policy.state_dict())
        trainer.run_iteration()
        expected = trainer.state_dict()
        assert expected['n_updates'] > 0
        assert not _exact(initial, expected['policy'])
        random.seed(8)
        np.random.seed(8)
        torch.manual_seed(8)
        ledger = InteractionLedger()
        direct_env = CountedEnv(make_pgmorl('MO-Hopper-v3'), ledger, 'training')
        selection_env = CountedEnv(make_pgmorl('MO-Hopper-v3'), ledger, 'selection')
        direct_env.reset(seed=8)
        direct_env.action_space.seed(8)
        selection_env.reset(seed=10008)
        selection_env.action_space.seed(10008)
        agent = native.GPILSContinuousAction(direct_env, seed=8, device='cpu', log=False,
                                             **dict(config, net_arch=[16, 16]))
        assert _exact(initial, agent.policy.state_dict())
        support = LinearSupport(num_objectives=3, epsilon=None, verbose=False)
        # Capture the real outer loop's local support object without changing it.
        with monkeypatch.context() as patch:
            patch.setattr(native, 'LinearSupport', lambda **kwargs: support)
            agent.train(total_timesteps=16, eval_env=selection_env, ref_point=np.zeros(3),
                num_eval_weights_for_front=5, num_eval_episodes_for_front=1,
                num_eval_weights_for_eval=5, timesteps_per_iter=16, checkpoints=False)
        for key in ('policy', 'target_policy'):
            assert _exact(expected[key], getattr(agent, key).state_dict())
        for key in ('q_nets', 'target_q_nets'):
            assert _exact(expected[key], [net.state_dict() for net in getattr(agent, key)])
        assert _exact(expected['policy_optimizer'], agent.policy_optim.state_dict())
        assert _exact(expected['q_optimizer'], agent.q_optim.state_dict())
        # SumTree stores a list of NumPy levels; the checkpoint stores each
        # level as a tensor. Compare every level without flattening the tree.
        assert _exact(expected['replay']['tree_nodes'],
                      [torch.as_tensor(level) for level in agent.replay_buffer.tree.nodes])
        assert expected['ledger'] == ledger.snapshot()
        assert len(support.ccs) == len(expected['support']['ccs'])
        for actual, wanted in zip(support.ccs, expected['support']['ccs']):
            np.testing.assert_array_equal(actual, wanted.numpy())

        # Restore the primary boundary's RNG after the independent native control.
        checkpoint = tmp_path / 'per.pt'
        torch.save(expected, checkpoint)
        trainer.close()
        trainer = GPILSTraining.load(checkpoint)
        trainer.run_iteration()
        uninterrupted = trainer.state_dict()
        script = tmp_path / 'recover.py'
        script.write_text(
            'import torch\n'
            'from threadpoolctl import threadpool_info, threadpool_limits\n'
            'from libmoon.solver.morl.gpils_workflow import GPILSTraining\n'
            'torch.set_num_threads(1)\n'
            'with threadpool_limits(limits=1, user_api="blas"):\n'
            f'    t=GPILSTraining.load({str(checkpoint)!r})\n'
            '    try:\n'
            '        t.run_iteration()\n'
            f'        torch.save(t.state_dict(), {str(tmp_path / "recovered.pt")!r})\n'
            '        assert all(p["num_threads"]==1 for p in threadpool_info())\n'
            '    finally:\n'
            '        t.close()\n', encoding='utf-8')
        child = subprocess.run([sys.executable, '-I', str(script)], capture_output=True, text=True)
        assert child.returncode == 0, child.stdout + child.stderr
        actual = torch.load(tmp_path / 'recovered.pt', weights_only=True)
        assert _exact(uninterrupted, actual)
        assert uninterrupted['ledger']['training_interactions'] == 32
        assert _exact(uninterrupted['replay']['tree_nodes'], actual['replay']['tree_nodes'])
        assert uninterrupted['selection_env_rng'] == actual['selection_env_rng']
        assert json.loads(actual['agent_rng']) == json.loads(uninterrupted['agent_rng'])
    finally:
        trainer.close()
        for env in (direct_env, selection_env):
            if env is not None:
                env.close()
        if resumed is not None:
            resumed.close()


def test_failed_iteration_cannot_overwrite_last_valid_checkpoint(tmp_path, monkeypatch):
    trainer = GPILSTraining('MO-Hopper-v3', 0, timesteps_per_iteration=16,
        selection_episodes=1, net_arch=(16, 16), buffer_size=64, batch_size=4,
        learning_starts=4, gradient_updates=1, per=True)
    try:
        checkpoint = tmp_path / 'initial.pt'
        trainer.save(checkpoint)
        original = checkpoint.read_bytes()
        trainer._busy = True
        with pytest.raises(RuntimeError, match='complete GPI-LS iteration'):
            trainer.save(checkpoint)
        trainer._busy = False
        def fail(**kwargs):
            raise RuntimeError('native learner failed before completing the iteration')
        monkeypatch.setattr(trainer.agent, 'train_iteration', fail)
        with pytest.raises(RuntimeError, match='native learner failed'):
            trainer.run_iteration()
        assert trainer._failed and not trainer._busy
        for action in (lambda: trainer.run_iteration(), lambda: trainer.save(checkpoint),
                       lambda: trainer.evaluate([[1/3]*3])):
            with pytest.raises(RuntimeError):
                action()
        assert checkpoint.read_bytes() == original
        assert trainer.iterations == trainer.ledger.training == 0
        fresh = GPILSTraining.load(checkpoint)
        try:
            fresh.run_iteration()
            assert fresh.iterations == 1 and fresh.ledger.training == 16
            assert fresh.agent._n_updates > 0
        finally:
            fresh.close()
    finally:
        trainer.close()
