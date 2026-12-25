"""Native replay updates and invalid-checkpoint cleanup, without training queues."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip('cdd')
pytest.importorskip('morl_baselines')

from libmoon.solver.morl.morld_workflow import Runner
from libmoon.solver.morl import gpils_workflow as gpils


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def receipt(name, data):
    destination = os.environ.get('LIBMOON_LIFECYCLE_RECEIPTS')
    if destination:
        folder = Path(destination)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (name + '.json')).write_text(json.dumps(data, indent=2), encoding='utf-8')


def assert_references(runner):
    shared = runner.algo.population[0].wrapped.buffer
    assert len(runner.algo.population) == 6
    for policy in runner.algo.population:
        learner = policy.wrapped
        assert learner.buffer is shared
        assert learner.autotune
        assert learner.log_alpha.is_leaf and learner.log_alpha.requires_grad
        assert any(parameter is learner.log_alpha for group in learner.a_optimizer.param_groups for parameter in group['params'])
        # Native initialization uses a scalar; native updates use a length-one
        # tensor. The value and optimizer parameter identity are the contract.
        assert torch.equal(learner.alpha_tensor.reshape(-1), learner.log_alpha.exp().reshape(-1))


def test_morld_six_native_updates_preserve_shared_replay_and_alpha_references(tmp_path):
    torch.set_num_threads(1)
    original = Runner('MO-HalfCheetah-v2', 5, 'cpu', tmp_path / 'prefix')
    restored = None
    try:
        for policy in original.algo.population:
            policy.wrapped.batch_size = 2
        assert_references(original)
        buffer = original.algo.population[0].wrapped.buffer
        rng = np.random.RandomState(19)
        for _ in range(4):
            buffer.add(rng.normal(size=original.env.observation_space.shape),
                       rng.uniform(-.2, .2, size=original.env.action_space.shape),
                       rng.normal(size=(2,)), rng.normal(size=original.env.observation_space.shape), False)
        original.algo.archive.add(original.algo.population[0], np.array([1., 2.]))
        original.save()
        prefix = tmp_path / 'prefix/checkpoint-latest.pt'
        initial = torch.load(prefix, weights_only=True)
        for policy in original.algo.population:
            policy.wrapped.update()
        assert original.updates == 6
        original.output = tmp_path / 'control'
        original.output.mkdir()
        original.save()
        expected = torch.load(original.output / 'checkpoint-latest.pt', weights_only=True)
        assert not exact(initial['policies'], expected['policies'])
        restored = Runner('MO-HalfCheetah-v2', 5, 'cpu', tmp_path / 'prefix')
        for policy in restored.algo.population:
            policy.wrapped.batch_size = 2
        restored.load()
        assert_references(restored)
        for policy in restored.algo.population:
            policy.wrapped.update()
        assert_references(restored)
        restored.save()
        assert exact(expected, torch.load(prefix, weights_only=True))
        assert len(restored.algo.archive.individuals) == 1
        receipt('morld-references', dict(native_update_calls=12, synthetic_replay_rows=4,
            environment_steps=0, shared_replay=True, alpha_optimizer_reference=True, next_updates_exact=True))
    finally:
        original.env.close(); original.selection_env.close()
        if restored is not None:
            restored.env.close(); restored.selection_env.close()


@pytest.fixture(scope='module')
def gpils_boundary(tmp_path_factory):
    path = tmp_path_factory.mktemp('gpils-guards') / 'initial.pt'
    trainer = gpils.GPILSTraining('MO-Hopper-v3', 7, timesteps_per_iteration=16,
        selection_episodes=1, net_arch=(16, 16), buffer_size=64, batch_size=4,
        learning_starts=4, gradient_updates=1, per=True)
    try:
        trainer.save(path)
    finally:
        trainer.close()
    return path


@pytest.mark.parametrize('fault', ['schema', 'device', 'task', 'counter', 'model'])
def test_gpils_invalid_checkpoint_rejects_and_closes_created_environments(gpils_boundary, tmp_path, monkeypatch, fault):
    original_bytes = gpils_boundary.read_bytes()
    state = copy.deepcopy(torch.load(gpils_boundary, weights_only=True))
    device = 'cpu'
    if fault == 'schema':
        state['schema'] = 'invalid-schema'
    elif fault == 'device':
        device = 'cuda'
    elif fault == 'task':
        state['contract'] = {}
    elif fault == 'counter':
        state['global_step'] += 1
    else:
        del state['policy'][next(iter(state['policy']))]
    malformed = tmp_path / 'malformed.pt'
    torch.save(state, malformed)
    make = gpils.make_pgmorl
    created = []

    def tracked_make(task):
        env = make(task)
        entry = dict(closed=0)
        created.append(entry)
        close = env.close

        def tracked_close():
            entry['closed'] += 1
            close()

        env.close = tracked_close
        return env

    monkeypatch.setattr(gpils, 'make_pgmorl', tracked_make)
    with pytest.raises((ValueError, RuntimeError)):
        gpils.GPILSTraining.load(malformed, device=device)
    if fault in ['schema', 'device', 'task']:
        assert not created, 'Rejected metadata reached learner/environment construction'
    else:
        assert len(created) == 2 and all(x['closed'] == 1 for x in created)
    assert gpils_boundary.read_bytes() == original_bytes
    receipt('gpils-guard-' + fault, dict(training_steps=0, native_updates=0,
        environments_constructed=len(created), environments_closed=sum(x['closed'] for x in created)))
