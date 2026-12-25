"""Run MORL/D with shared replay on LibMOON's continuous-control tasks."""
import argparse
import copy
import json
import os
import random
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from morl_baselines.multi_policy.morld.morld import MORLD

from libmoon.solver.morl.capql_baselines import TRAINING_BUDGETS, _atomic_torch_save, _cpu, _rng_state, _restore_rng
from libmoon.solver.morl.morl_baselines_adapter import (
    CompactMORLDArchive, InteractionLedger, evaluate_mosac, register_libmoon_tasks, selection_environment,
)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def now():
    return datetime.now(timezone.utc).isoformat()


class Runner:
    def __init__(self, task, seed, device, out):
        self.task, self.seed, self.device = task, seed, device
        self.output = Path(out)
        self.output.mkdir(parents=True, exist_ok=True)
        self.ledger = InteractionLedger()
        self.updates = 0
        self.started = time.perf_counter()
        self.segment_start = 0
        self.status = dict(method='MORL/D', environment=task, seed=seed, device=device,
                           state='initializing', started_utc=now(),
                           training_budget=TRAINING_BUDGETS[task])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        ids = register_libmoon_tasks(self.ledger, self._on_step)
        self.env = gym.make(ids[task])
        self.env.reset(seed=seed)
        self.env.action_space.seed(seed)
        self.selection_env = selection_environment(task, self.ledger)
        self.selection_env.reset(seed=seed + 10000)
        self.selection_env.action_space.seed(seed + 10000)
        self.algo = MORLD(env=self.env, policy_name='MOSAC', policy_args={'device': torch.device(device)},
                          scalarization_method='ws', evaluation_mode='ser', gamma=0.99,
                          exchange_every=50000, pop_size=6, neighborhood_size=1,
                          update_passes=10, shared_buffer=True, sharing_mechanism=[],
                          weight_adaptation_method='PSA' if self.env.unwrapped.reward_dim == 2 else None,
                          seed=seed, log=False, device=torch.device(device))
        self.algo.archive = CompactMORLDArchive()
        self.ref = np.zeros(self.env.unwrapped.reward_dim)
        # Instrument the real upstream update, without changing its optimizer.
        for policy in self.algo.population:
            original = policy.wrapped.update
            def counted_update(original=original):
                result = original()
                self.updates += 1
                if self.updates == 1 or self.updates % 1000 == 0:
                    self.publish('running')
                return result
            policy.wrapped.update = counted_update

    def _on_step(self, ledger):
        if ledger.training and ledger.training % 1000 == 0:
            self.publish('running')

    def publish(self, state):
        elapsed = time.perf_counter() - self.started
        self.status.update(state=state, observed_utc=now(), optimizer_updates=self.updates,
                           segment_elapsed_seconds=elapsed,
                           segment_training_interactions=self.ledger.training - self.segment_start,
                           training_interactions_per_second=(self.ledger.training - self.segment_start)/max(elapsed, 1e-9),
                           **self.ledger.snapshot())
        write_json(self.output / 'status.json', self.status)
        if self.updates == 1 or self.ledger.training % 10000 == 0:
            print(json.dumps(self.status), flush=True)

    def save(self):
        a = self.algo
        b = a.population[0].wrapped.buffer
        n = b.size
        data = dict(schema='libmoon-morld-checkpoint-v1', task=self.task, seed=self.seed, device=self.device,
                    training=a.global_step, ledger=self.ledger.snapshot(), updates=self.updates,
                    current_policy=a.current_policy, iteration=a.iteration,
                    generator=json.dumps(a.np_random.bit_generator.state), rng=_rng_state(),
                    action_rng=json.dumps(self.env.action_space.np_random.bit_generator.state),
                    env_rng=json.dumps(self.env.unwrapped.np_random.bit_generator.state),
                    selection_rng=json.dumps(self.selection_env.unwrapped.np_random.bit_generator.state),
                    replay=dict(size=b.size, ptr=b.ptr, max_size=b.max_size,
                                obs=torch.from_numpy(b.obs[:n].copy()), next_obs=torch.from_numpy(b.next_obs[:n].copy()),
                                actions=torch.from_numpy(b.actions[:n].copy()), rewards=torch.from_numpy(b.rewards[:n].copy()),
                                dones=torch.from_numpy(b.dones[:n].copy())),
                    policies=[dict(state=p.wrapped.get_save_dict(save_replay_buffer=False),
                                   global_step=p.wrapped.global_step) for p in a.population],
                    archive=[dict(id=x['id'], weights=torch.from_numpy(x['weights'].copy()),
                                  actor=x['actor'].state_dict(), evaluation=torch.from_numpy(y.copy()))
                             for x, y in zip(a.archive.individuals, a.archive.evaluations)])
        # numpy weights returned by upstream are converted for weights_only loading.
        for p in data['policies']:
            p['state']['weights'] = torch.from_numpy(np.asarray(p['state']['weights']).copy())
        _atomic_torch_save(_cpu(data), self.output / 'checkpoint-latest.pt')

    def load(self):
        state = torch.load(self.output / 'checkpoint-latest.pt', map_location='cpu', weights_only=True)
        if (state['schema'], state['task'], state['seed'], state['device']) != (
                'libmoon-morld-checkpoint-v1', self.task, self.seed, self.device):
            raise ValueError('MORL/D checkpoint does not match this task or backend')
        a = self.algo
        self.ledger.training = state['ledger']['training_interactions']
        self.ledger.selection = state['ledger']['selection_interactions']
        self.ledger.final_evaluation = state['ledger']['final_evaluation_interactions']
        self.segment_start = self.ledger.training
        self.updates = state['updates']
        a.global_step, a.current_policy, a.iteration = state['training'], state['current_policy'], state['iteration']
        a.np_random.bit_generator.state = json.loads(state['generator'])
        self.env.action_space.np_random.bit_generator.state = json.loads(state['action_rng'])
        self.env.unwrapped.np_random.bit_generator.state = json.loads(state['env_rng'])
        self.selection_env.unwrapped.np_random.bit_generator.state = json.loads(state['selection_rng'])
        b = a.population[0].wrapped.buffer
        rb = state['replay']
        if b.max_size != rb['max_size']:
            raise ValueError('MORL/D replay capacity changed')
        n = rb['size']
        for name in ('obs', 'next_obs', 'actions', 'rewards', 'dones'):
            getattr(b, name)[:n] = rb[name].numpy()
        b.size, b.ptr = n, rb['ptr']
        for p, saved in zip(a.population, state['policies']):
            values = saved['state']
            obj = p.wrapped
            obj.actor.load_state_dict(values['actor_state_dict'])
            obj.qf1.load_state_dict(values['qf1_state_dict'])
            obj.qf2.load_state_dict(values['qf2_state_dict'])
            obj.qf1_target.load_state_dict(values['qf1_target_state_dict'])
            obj.qf2_target.load_state_dict(values['qf2_target_state_dict'])
            obj.actor_optimizer.load_state_dict(values['actor_optimizer_state_dict'])
            obj.q_optimizer.load_state_dict(values['q_optimizer_state_dict'])
            if obj.autotune:
                with torch.no_grad():
                    obj.log_alpha.copy_(values['log_alpha'].to(obj.device))
                obj.a_optimizer.load_state_dict(values['a_optimizer_state_dict'])
                obj.alpha_tensor = obj.log_alpha.exp()
            obj.alpha = values['alpha']
            p.weights = values['weights'].numpy().copy()
            obj.set_weights(p.weights)
            obj.global_step = saved['global_step']
        a.archive = CompactMORLDArchive()
        for saved in state['archive']:
            actor = copy.deepcopy(a.population[0].wrapped.actor).cpu()
            actor.load_state_dict(saved['actor'])
            a.archive.individuals.append(dict(id=saved['id'], weights=saved['weights'].numpy().copy(), actor=actor))
            a.archive.evaluations.append(saved['evaluation'].numpy().copy())
        _restore_rng(state['rng'])

    def train(self, budget, resume):
        if budget <= 0:
            raise ValueError('Training budget must be positive')
        self.status.update(training_budget=budget, budget_units='environment_transitions')
        if resume:
            self.load()
        else:
            self.publish('selection_initial')
            self.algo._MORLD__eval_all_policies(self.selection_env, 5, 50, self.ref, None)
        self.publish('running')
        while self.ledger.training < budget:
            amount = min(self.algo.exchange_every, budget - self.ledger.training)
            policy = self.algo._MORLD__select_candidate()
            policy.wrapped.train(amount, eval_env=self.selection_env, start_time=time.time())
            self.algo.global_step += amount
            for p in self.algo.population:
                p.wrapped.global_step = self.algo.global_step
            self.algo._MORLD__update_others(policy)
            evaluations = self.algo._MORLD__eval_all_policies(self.selection_env, 5, 50, self.ref, None)
            self.algo._MORLD__share(policy)
            self.algo._MORLD__adapt_weights(evaluations)
            self.algo._MORLD__adapt_ref_point()
            self.save()
            self.publish('running')
        self.publish('evaluating')
        result = evaluate_mosac(self.task, self.seed, self.algo.archive, self.ledger)
        write_json(self.output / 'evaluation.json', result)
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
        parser.error('--budget must be a positive number of environment transitions')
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
            stream.write(traceback.format_exc() + '\n')
        raise
    finally:
        runner.env.close()
        runner.selection_env.close()


if __name__ == '__main__':
    main()
