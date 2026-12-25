"""Prediction-guided population training on LibMOON continuous-control tasks.

This runs MORL-Baselines' warmup, prediction, selection and evolutionary
phases. Its upstream implementation does not contain the paper's final
policy-family interpolation; output is the discrete policy archive.
"""
import argparse
import copy
import json
import os
import random
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import mo_gymnasium as mo_gym
import numpy as np
import torch
from morl_baselines.common.pareto import ParetoArchive
from morl_baselines.multi_policy.pgmorl.pgmorl import PGMORL

from libmoon.problem.morl.pgmorl import make_pgmorl
from libmoon.solver.morl.pgmorl_predictor import stabilize_predictor
from libmoon.solver.morl.capql_baselines import (
    PREFERENCES, TRAINING_BUDGETS, _atomic_torch_save, _cpu, _rng_state, _restore_rng,
)
from libmoon.solver.morl.morl_baselines_adapter import (
    CountedEnv, InteractionLedger, NormalizedObservationEvaluation,
    pooled_observation_stats, register_libmoon_tasks, selection_environment,
)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def now():
    return datetime.now(timezone.utc).isoformat()


def to_torch_stats(stats):
    return dict(mean=torch.from_numpy(np.asarray(stats['mean']).copy()),
                variance=torch.from_numpy(np.asarray(stats['variance']).copy()), epsilon=stats['epsilon'])


def selection_rng_state(env):
    """RNG used by unseeded internal evaluation resets, independently of PPO."""
    return json.dumps(env.unwrapped.np_random.bit_generator.state)


def restore_selection_rng(env, saved):
    env.unwrapped.np_random.bit_generator.state = json.loads(saved)


class ObservationTrackedArchive(ParetoArchive):
    def __init__(self, vector_env):
        super().__init__()
        self.vector_env = vector_env

    def add(self, candidate, evaluation):
        key = tuple(evaluation)
        existed = any(tuple(v) == key for v in self.evaluations)
        super().add(candidate, evaluation)
        if not existed:
            for individual, value in zip(self.individuals, self.evaluations):
                if tuple(value) == key:
                    individual.observation_statistics = to_torch_stats(pooled_observation_stats(self.vector_env))
                    break


def wrappers(vector_env):
    result = []
    for env in vector_env.envs:
        entry = []
        current = env
        while hasattr(current, 'env'):
            if isinstance(current, gym.wrappers.NormalizeObservation):
                rms = current.obs_rms
                entry.append(dict(kind='observation', mean=torch.as_tensor(np.array(rms.mean)),
                                  variance=torch.as_tensor(np.array(rms.var)), count=float(rms.count)))
            if isinstance(current, mo_gym.wrappers.MONormalizeReward):
                rms = current.return_rms
                entry.append(dict(kind='reward', idx=current.idx, mean=torch.as_tensor(np.array(rms.mean)),
                                  variance=torch.as_tensor(np.array(rms.var)), count=float(rms.count),
                                  discounted=torch.as_tensor(np.array(current.discounted_reward))))
            current = current.env
        result.append(entry)
    return result


def restore_wrappers(vector_env, saved):
    for env, expected in zip(vector_env.envs, saved):
        index = 0
        current = env
        while hasattr(current, 'env'):
            kind = ('observation' if isinstance(current, gym.wrappers.NormalizeObservation) else
                    'reward' if isinstance(current, mo_gym.wrappers.MONormalizeReward) else None)
            if kind is not None:
                state = expected[index]
                if state['kind'] != kind or (kind == 'reward' and state['idx'] != current.idx):
                    raise ValueError('PPO normalizer order changed')
                rms = current.obs_rms if kind == 'observation' else current.return_rms
                rms.mean, rms.var, rms.count = state['mean'].numpy().copy(), state['variance'].numpy().copy(), state['count']
                if kind == 'reward':
                    current.discounted_reward = state['discounted'].numpy().copy()
                index += 1
            current = current.env
        if index != len(expected):
            raise ValueError('PPO normalizer count changed')


def policy_state(agent):
    return dict(id=agent.id, seed=agent.seed, global_step=agent.global_step,
                np_weights=torch.from_numpy(np.asarray(agent.np_weights).copy()),
                weights=agent.weights, network=agent.networks.state_dict(),
                optimizer=agent.optimizer.state_dict(), generator=json.dumps(agent.np_random.bit_generator.state),
                observation_statistics=getattr(agent, 'observation_statistics', None))


class Runner:
    def __init__(self, task, seed, device, output, *, algorithm_options=None):
        allowed = {'num_envs', 'pop_size', 'warmup_iterations',
                   'steps_per_iteration', 'evolutionary_iterations'}
        if algorithm_options is not None and (not isinstance(algorithm_options, dict)
                or set(algorithm_options) - allowed
                or any(type(value) is not int or value < 1 for value in algorithm_options.values())):
            raise ValueError('PG-MORL schedule options must be supported positive integers')
        self.algorithm_options = copy.deepcopy(algorithm_options)
        self.task, self.seed, self.device = task, seed, device
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.ledger = InteractionLedger()
        self.updates, self.iteration, self.remaining_generation = 0, 0, 0
        self.stage = 'initial'
        self.started = time.perf_counter()
        self.segment_start = 0
        self.status = dict(method='PG-MORL evolutionary archive', environment=task, seed=seed, device=device,
                           state='initializing', started_utc=now(), training_budget=TRAINING_BUDGETS[task],
                           interpolation='not implemented by upstream')
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        ids = register_libmoon_tasks(self.ledger, self.on_step)
        reward_dim = len(PREFERENCES[task][0])
        self.ref = np.zeros(reward_dim)
        self.algo = PGMORL(env_id=ids[task], origin=self.ref, seed=seed, log=False,
                          device=torch.device(device), **(algorithm_options or {}))
        stabilize_predictor(self.algo.predictor)
        self.algo.archive = ObservationTrackedArchive(self.algo.env)
        self.algo.num_eval_weights_for_eval = 50
        self.selection_env = NormalizedObservationEvaluation(selection_environment(task, self.ledger), self.algo.env)
        self.selection_env.reset(seed=seed + 10000)
        self.selection_rng_origin = 'seeded_at_construction'
        self.current_evals = [np.zeros(reward_dim) for _ in self.algo.agents]
        self.instrument()

    def instrument(self):
        for policy in self.algo.agents:
            if getattr(policy, '_libmoon_instrumented', False):
                continue
            original = policy.update
            def counted(original=original):
                before = next(iter(original.__self__.networks.parameters())).detach().clone()
                result = original()
                after = next(iter(original.__self__.networks.parameters())).detach()
                if not torch.isfinite(after).all() or torch.equal(before, after):
                    raise FloatingPointError('PPO update was non-finite or did not change its network')
                self.updates += 1
                if self.updates == 1 or self.updates % 10 == 0:
                    self.publish('running')
                return result
            policy.update = counted
            policy._libmoon_instrumented = True

    def on_step(self, ledger):
        if ledger.training and ledger.training % 20000 == 0:
            self.publish('running')

    def publish(self, status):
        elapsed = time.perf_counter() - self.started
        self.status.update(state=status, observed_utc=now(), iteration=self.iteration,
                           phase=self.stage, ppo_updates=self.updates, segment_elapsed_seconds=elapsed,
                           training_interactions_per_second=(self.ledger.training-self.segment_start)/max(elapsed, 1e-9),
                           **self.ledger.snapshot())
        write_json(self.output / 'status.json', self.status)
        if self.updates == 1 or self.ledger.training % 100000 == 0:
            print(json.dumps(self.status), flush=True)

    def save(self):
        a = self.algo
        pred = a.predictor
        data = dict(schema='libmoon-pgmorl-archive-checkpoint-v2', task=self.task, seed=self.seed,
                    device=self.device, ledger=self.ledger.snapshot(), updates=self.updates,
                    iteration=self.iteration, remaining_generation=self.remaining_generation, stage=self.stage,
                    global_step=a.global_step, rng=_rng_state(), generator=json.dumps(a.np_random.bit_generator.state),
                    selection_env_rng=selection_rng_state(self.selection_env),
                    selection_rng_origin=self.selection_rng_origin,
                    normalizers=wrappers(a.env), current_evals=[torch.from_numpy(x.copy()) for x in self.current_evals],
                    agents=[policy_state(x) for x in a.agents],
                    population=[[policy_state(x) for x in group] for group in a.population.bins],
                    population_evals=[[torch.from_numpy(np.asarray(x).copy()) for x in group]
                                      for group in a.population.bins_evals],
                    archive=[dict(policy=policy_state(x), evaluation=torch.from_numpy(np.asarray(y).copy()))
                             for x, y in zip(a.archive.individuals, a.archive.evaluations)],
                    predictor=dict(previous=[torch.from_numpy(np.asarray(x).copy()) for x in pred.previous_performance],
                                   next=[torch.from_numpy(np.asarray(x).copy()) for x in pred.next_performance],
                                   weights=[torch.from_numpy(np.asarray(x).copy()) for x in pred.used_weight]))
        if self.algorithm_options is not None:
            data['algorithm_options'] = self.algorithm_options
        _atomic_torch_save(_cpu(data), self.output / 'checkpoint-latest.pt')

    def _restore_policy(self, saved):
        result = copy.deepcopy(self.algo.agents[0])
        result.id, result.seed, result.global_step = saved['id'], saved['seed'], saved['global_step']
        result.networks.load_state_dict(saved['network'])
        result.optimizer.load_state_dict(saved['optimizer'])
        result.np_weights = saved['np_weights'].numpy().copy()
        result.weights = saved['weights'].to(result.device)
        result.np_random.bit_generator.state = json.loads(saved['generator'])
        if saved['observation_statistics'] is not None:
            result.observation_statistics = saved['observation_statistics']
        return result

    def load(self, *, for_training=False):
        saved = torch.load(self.output / 'checkpoint-latest.pt', map_location='cpu', weights_only=True)
        schema = saved['schema']
        if schema not in ('libmoon-pgmorl-archive-checkpoint-v1', 'libmoon-pgmorl-archive-checkpoint-v2') or (
                saved['task'], saved['seed'], saved['device']) != (self.task, self.seed, self.device):
            raise ValueError('PG-MORL checkpoint does not match this task or backend')
        if saved.get('algorithm_options') != self.algorithm_options:
            raise ValueError('PG-MORL checkpoint population or rollout schedule differs')
        selection_rng = saved.get('selection_env_rng')
        if schema == 'libmoon-pgmorl-archive-checkpoint-v2' and selection_rng is None:
            raise ValueError('PG-MORL v2 checkpoint is missing selection environment RNG')
        if selection_rng is None and for_training:
            warnings.warn('Legacy PG-MORL checkpoint lacks selection environment RNG; '
                          'continuation does not reproduce the historical selection reset sequence.',
                          RuntimeWarning, stacklevel=2)
        a = self.algo
        self.ledger.training = saved['ledger']['training_interactions']
        self.ledger.selection = saved['ledger']['selection_interactions']
        self.ledger.final_evaluation = saved['ledger']['final_evaluation_interactions']
        self.segment_start = self.ledger.training
        self.updates, self.iteration = saved['updates'], saved['iteration']
        self.remaining_generation, self.stage = saved['remaining_generation'], saved['stage']
        a.global_step = saved['global_step']
        a.np_random.bit_generator.state = json.loads(saved['generator'])
        restore_wrappers(a.env, saved['normalizers'])
        self.current_evals = [x.numpy().copy() for x in saved['current_evals']]
        a.agents = [self._restore_policy(x) for x in saved['agents']]
        # During warmup upstream explicitly shares one NumPy generator across
        # all agents. Rebuilding six generators with identical state would
        # repeat shuffles rather than reproduce their shared sequence.
        if self.stage in ('initial', 'warmup'):
            for agent in a.agents:
                agent.np_random = a.np_random
        a.networks = [x.networks for x in a.agents]
        a.population.bins = [[self._restore_policy(x) for x in group] for group in saved['population']]
        a.population.bins_evals = [[x.numpy().copy() for x in group] for group in saved['population_evals']]
        a.archive = ObservationTrackedArchive(a.env)
        for item in saved['archive']:
            a.archive.individuals.append(self._restore_policy(item['policy']))
            a.archive.evaluations.append(item['evaluation'].numpy().copy())
        a.predictor.previous_performance = [x.numpy().copy() for x in saved['predictor']['previous']]
        a.predictor.next_performance = [x.numpy().copy() for x in saved['predictor']['next']]
        a.predictor.used_weight = [x.numpy().copy() for x in saved['predictor']['weights']]
        self.instrument()
        if selection_rng is not None:
            restore_selection_rng(self.selection_env, selection_rng)
            self.selection_rng_origin = saved.get('selection_rng_origin', 'recorded_at_checkpoint')
        else:
            self.selection_rng_origin = 'legacy_missing_at_load'
        _restore_rng(saved['rng'])

    def evaluate(self):
        env = CountedEnv(make_pgmorl(self.task), self.ledger, 'final_evaluation')
        rows = []
        for policy, internal in zip(self.algo.archive.individuals, self.algo.archive.evaluations):
            network = policy.networks.cpu().eval()
            stats = policy.observation_statistics
            mean, variance, eps = stats['mean'].numpy(), stats['variance'].numpy(), stats['epsilon']
            episodes = []
            for index in range(21):
                deterministic = index == 20
                obs, _ = env.reset(seed=320000 if deterministic else 300000 + index)
                if not deterministic:
                    torch.manual_seed(310000 + index)
                ret = np.zeros(len(internal), dtype=np.float64)
                steps = 0
                while True:
                    normalized = np.clip((obs-mean)/np.sqrt(variance+eps), -10, 10)
                    x = torch.as_tensor(normalized, dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        act = network.actor_mean(x) if deterministic else network.get_action_and_value(x)[0]
                    obs, reward, terminated, truncated, _ = env.step(act.squeeze(0).numpy())
                    ret += reward
                    steps += 1
                    if terminated or truncated:
                        break
                episodes.append(dict(deterministic=deterministic, length=steps, **{'return': ret.tolist()}))
            rows.append(dict(selection_discounted_return=np.asarray(internal).tolist(), episodes=episodes,
                             mean_stochastic_return=np.mean([r['return'] for r in episodes[:20]], axis=0).tolist()))
        env.close()
        choices = []
        for pref in PREFERENCES[self.task]:
            index = int(np.argmax([np.dot(pref, x) for x in self.algo.archive.evaluations]))
            choices.append(dict(preference=pref, archive_index=index,
                                mean_stochastic_return=rows[index]['mean_stochastic_return']))
        return dict(environment=self.task, seed=self.seed, archive=rows, preference_choices=choices,
                    interpolation='not implemented', **self.ledger.snapshot())

    def train(self, budget, resume):
        if budget <= 0:
            raise ValueError('Training budget must be positive')
        a = self.algo
        maximum = budget // (a.steps_per_iteration * a.num_envs * a.pop_size)
        if maximum < a.warmup_iterations + 1:
            raise ValueError('Budget does not include warmup and an evolutionary iteration')
        self.status.update(training_budget=budget, budget_units='nominal_rollout_slots',
                           complete_population_iterations=maximum)
        if resume:
            self.load(for_training=True)
        if self.stage == 'initial':
            self.publish('selection_initial')
            a._PGMORL__eval_all_agents(self.selection_env, self.current_evals, self.ref, None, False)
            self.stage = 'warmup'
            self.save()
        a.start_time = time.time()
        while self.iteration < a.warmup_iterations:
            a._PGMORL__train_all_agents(self.iteration, maximum)
            self.iteration += 1
            self.save()
            self.publish('running')
        if self.stage == 'warmup':
            a._PGMORL__eval_all_agents(self.selection_env, self.current_evals, self.ref)
            self.stage = 'evolution'
            self.save()
        while self.iteration < maximum:
            if not self.remaining_generation:
                a._PGMORL__task_weight_selection(self.ref)
                self.instrument()
                self.remaining_generation = min(a.evolutionary_iterations, maximum-self.iteration)
            a._PGMORL__train_all_agents(self.iteration, maximum)
            self.iteration += 1
            self.remaining_generation -= 1
            if not self.remaining_generation:
                a._PGMORL__eval_all_agents(self.selection_env, self.current_evals, self.ref)
            self.save()
            self.publish('running')
        self.publish('evaluating')
        write_json(self.output / 'evaluation.json', self.evaluate())
        self.publish('completed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--environment', choices=list(TRAINING_BUDGETS), required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--output', required=True)
    parser.add_argument('--budget', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.budget is not None and args.budget <= 0:
        parser.error('--budget must be a positive number of nominal rollout slots')
    torch.set_num_threads(1)
    root = Path(args.output)
    if not args.resume and (root / 'status.json').exists():
        raise FileExistsError('Existing run evidence; use a new output or --resume')
    runner = Runner(args.environment, args.seed, args.device, root)
    try:
        runner.train(TRAINING_BUDGETS[args.environment] if args.budget is None else args.budget, args.resume)
    except BaseException as exc:
        runner.status['exception'] = repr(exc)
        runner.publish('failed')
        with (root / 'failure.txt').open('a', encoding='utf-8') as stream:
            stream.write(traceback.format_exc()+'\n')
        raise
    finally:
        runner.algo.env.close()
        runner.selection_env.close()


if __name__ == '__main__':
    main()
