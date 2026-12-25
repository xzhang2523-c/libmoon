"""Selection reset RNG is a separate PG-MORL checkpoint state."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip('mujoco')
pytest.importorskip('morl_baselines')
from libmoon.problem.morl.pgmorl import make_pgmorl
from libmoon.solver.morl.morl_baselines_adapter import InteractionLedger
from libmoon.solver.morl.pgmorl_baselines_workflow import Runner


class InertPolicy:
    def __init__(self):
        self.id = self.seed = self.global_step = 0
        self.device = torch.device('cpu')
        self.np_weights = np.asarray([.5, .5])
        self.weights = torch.tensor([.5, .5])
        self.networks = torch.nn.Linear(2, 1)
        self.optimizer = torch.optim.Adam(self.networks.parameters())
        self.np_random = np.random.default_rng(7)

    def update(self):
        raise AssertionError('This checkpoint fixture must not perform a policy update')


def inert_runner(output, selection_env):
    runner = object.__new__(Runner)
    runner.task, runner.seed, runner.device = 'MO-Humanoid-v2', 7, 'cpu'
    runner.output = output
    output.mkdir(parents=True, exist_ok=True)
    runner.algorithm_options = None
    runner.ledger = InteractionLedger()
    runner.updates = runner.iteration = runner.remaining_generation = 0
    runner.stage = 'initial'
    runner.current_evals = [np.zeros(2)]
    runner.selection_env = selection_env
    runner.selection_rng_origin = 'seeded_at_construction'
    runner.algo = SimpleNamespace(
        global_step=0, np_random=np.random.default_rng(8), env=SimpleNamespace(envs=[]),
        agents=[InertPolicy()], population=SimpleNamespace(bins=[], bins_evals=[]),
        archive=SimpleNamespace(individuals=[], evaluations=[]),
        predictor=SimpleNamespace(previous_performance=[], next_performance=[], used_weight=[]))
    return runner


def test_humanoid_selection_reset_sequence_survives_actual_save_load(tmp_path):
    first, second = make_pgmorl('MO-Humanoid-v2'), make_pgmorl('MO-Humanoid-v2')
    try:
        first.reset(seed=10007)
        second.reset(seed=10007)
        first.reset()
        runner = inert_runner(tmp_path, first)
        runner.save()
        expected = [first.reset()[0].copy() for _ in range(2)]
        restored = inert_runner(tmp_path, second)
        restored.load(for_training=True)
        actual = [second.reset()[0].copy() for _ in range(2)]
        for before, after in zip(expected, actual):
            np.testing.assert_array_equal(before, after)
        assert restored.ledger.snapshot() == runner.ledger.snapshot()
        assert restored.updates == 0
        assert json.loads(json.dumps(first.unwrapped.np_random.bit_generator.state)) == (
            second.unwrapped.np_random.bit_generator.state)
    finally:
        first.close()
        second.close()


def test_legacy_selection_rng_gap_is_disclosed_and_persists_in_v2(tmp_path):
    env = SimpleNamespace(unwrapped=SimpleNamespace(np_random=np.random.default_rng(11)))
    runner = inert_runner(tmp_path, env)
    runner.save()
    path = tmp_path / 'checkpoint-latest.pt'
    legacy = torch.load(path, map_location='cpu', weights_only=True)
    legacy['schema'] = 'libmoon-pgmorl-archive-checkpoint-v1'
    del legacy['selection_env_rng']
    legacy.pop('selection_rng_origin')
    torch.save(legacy, path)
    with pytest.warns(RuntimeWarning, match='lacks selection environment RNG'):
        runner.load(for_training=True)
    assert runner.selection_rng_origin == 'legacy_missing_at_load'
    runner.save()
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['schema'] == 'libmoon-pgmorl-archive-checkpoint-v2'
    assert saved['selection_rng_origin'] == 'legacy_missing_at_load'
    assert 'selection_env_rng' in saved


def test_missing_v2_selection_state_rejects_before_mutating_policy(tmp_path):
    env = SimpleNamespace(unwrapped=SimpleNamespace(np_random=np.random.default_rng(11)))
    runner = inert_runner(tmp_path, env)
    runner.save()
    path = tmp_path / 'checkpoint-latest.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    del saved['selection_env_rng']
    torch.save(saved, path)
    before = copy.deepcopy(runner.algo.agents[0].networks.state_dict())
    with pytest.raises(ValueError, match='missing selection environment RNG'):
        runner.load(for_training=True)
    for name, value in before.items():
        assert torch.equal(value, runner.algo.agents[0].networks.state_dict()[name])
