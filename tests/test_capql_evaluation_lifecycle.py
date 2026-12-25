"""A terminal evaluation must not change the next live CAPQL training update."""
import json
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip('mujoco')
pytest.importorskip('morl_baselines')
pytest.importorskip('mo_gymnasium')

from libmoon.solver.morl import capql_baselines as capql


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def receipt(name, data):
    destination = os.environ.get('LIBMOON_LIFECYCLE_RECEIPTS')
    if destination:
        path = Path(destination)
        path.mkdir(parents=True, exist_ok=True)
        (path / (name + '.json')).write_text(json.dumps(data, indent=2), encoding='utf-8')


@pytest.fixture(scope='module', params=['cpu', 'cuda'])
def boundary(request, tmp_path_factory):
    device = request.param
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is not available')
    torch.set_num_threads(1)
    root = Path(os.environ['LIBMOON_LIFECYCLE_BOUNDARIES']) if os.environ.get('LIBMOON_LIFECYCLE_BOUNDARIES') else tmp_path_factory.mktemp('capql-boundary')
    root.mkdir(parents=True, exist_ok=True)
    path = root / ('capql-' + device + '.pt')
    profile = dict(torch=str(torch.__version__), numpy=np.__version__, device=device, seed=17,
                   interactions=1002, task='MO-HalfCheetah-v2')
    metadata = path.with_suffix('.json')
    if path.exists():
        assert json.loads(metadata.read_text()) == profile, 'Cached software boundary has a different runtime/task'
    else:
        trainer = capql.CAPQLTraining(profile['task'], profile['seed'], device=device)
        try:
            for _ in range(profile['interactions']):
                trainer.step()
            assert trainer.optimizer_updates > 0
            trainer.save(path)
        finally:
            trainer.close()
        metadata.write_text(json.dumps(profile, indent=2), encoding='utf-8')
        receipt('prefix-' + device, dict(profile, prefix_training_steps=1002))
    return path, device


def modes(policy):
    return [module.training for module in policy.modules()]


def mixed_mode(policy):
    policy.train()
    children = list(policy.children())
    assert children
    children[0].eval()


def test_evaluation_preserves_next_update_after_success_and_failure(boundary, tmp_path, monkeypatch):
    checkpoint, device = boundary
    original_bytes = checkpoint.read_bytes()
    control = capql.CAPQLTraining.load(checkpoint, device=device)
    try:
        mixed_mode(control.agent.policy)
        control.step()
        expected = control.state_dict()
    finally:
        control.close()
    make = capql.make_pgmorl
    costs = {}
    for outcome in ['success', 'failure']:
        trainer = capql.CAPQLTraining.load(checkpoint, device=device)
        restored = None
        try:
            mixed_mode(trainer.agent.policy)
            before = trainer.state_dict()
            original_modes = modes(trainer.agent.policy)
            original_devices = [p.device for p in trainer.agent.policy.parameters()]
            events = dict(steps=0, failed_step_attempts=0, closed=0, reset_seeds=[])

            def make_evaluation(task):
                env = make(task)
                env._max_episode_steps = 2
                step, reset, close = env.step, env.reset, env.close

                def counted_step(action):
                    if outcome == 'failure' and events['steps'] == 2:
                        events['failed_step_attempts'] += 1
                        random.random(); np.random.random(); torch.rand(1)
                        raise ArithmeticError('controlled evaluation failure')
                    result = step(action)
                    events['steps'] += 1
                    return result

                def counted_reset(*args, **kwargs):
                    events['reset_seeds'].append(kwargs.get('seed'))
                    return reset(*args, **kwargs)

                def counted_close():
                    events['closed'] += 1
                    close()

                env.step, env.reset, env.close = counted_step, counted_reset, counted_close
                return env

            with monkeypatch.context() as patch:
                patch.setattr(capql, 'make_pgmorl', make_evaluation)
                patch.setitem(capql.PREFERENCES, trainer.environment, [[.5, .5]])
                if outcome == 'failure':
                    with pytest.raises(ArithmeticError, match='controlled evaluation failure'):
                        trainer.evaluate()
                else:
                    result = trainer.evaluate()
                    assert result['final_evaluation_interactions'] == 42
                    episodes = result['preferences'][0]['episodes']
                    assert len(episodes) == 21 and sum(e['deterministic'] for e in episodes) == 1
                    assert all(e['length'] == 2 for e in episodes)
                    assert events['reset_seeds'] == list(range(300000, 300020)) + [320000]
            assert events['closed'] == 1, 'Temporary evaluation environment leaked'
            assert modes(trainer.agent.policy) == original_modes
            assert [p.device for p in trainer.agent.policy.parameters()] == original_devices
            assert exact(before, trainer.state_dict()), 'Evaluation changed live optimizer/replay/RNG/environment state'
            trainer.step()
            assert exact(expected, trainer.state_dict()), 'Next real update differs after evaluation'
            assert trainer.optimizer_updates == before['optimizer_updates'] + 1
            saved = tmp_path / (outcome + '.pt')
            trainer.save(saved)
            restored = capql.CAPQLTraining.load(saved, device=device)
            assert exact(expected, restored.state_dict())
            costs[outcome] = dict(events, continuation_training_steps=1, next_update_exact=True,
                                  save_reload_exact=True)
        finally:
            trainer.close()
            if restored is not None:
                restored.close()
    assert checkpoint.read_bytes() == original_bytes
    receipt('evaluation-next-update-' + device, dict(device=device, control_training_steps=1, branches=costs))


def test_environment_construction_failure_preserves_live_state(boundary, monkeypatch):
    checkpoint, device = boundary
    trainer = capql.CAPQLTraining.load(checkpoint, device=device)
    try:
        mixed_mode(trainer.agent.policy)
        before, original_modes = trainer.state_dict(), modes(trainer.agent.policy)
        original_devices = [p.device for p in trainer.agent.policy.parameters()]

        def fail(*args, **kwargs):
            random.random(); np.random.random(); torch.rand(1)
            raise ArithmeticError('evaluation environment construction failed')

        monkeypatch.setattr(capql, 'make_pgmorl', fail)
        with pytest.raises(ArithmeticError, match='environment construction failed'):
            trainer.evaluate()
        assert modes(trainer.agent.policy) == original_modes
        assert [p.device for p in trainer.agent.policy.parameters()] == original_devices
        assert exact(before, trainer.state_dict())
    finally:
        trainer.close()
