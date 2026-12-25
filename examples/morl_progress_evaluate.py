"""Independently evaluate a saved intermediate policy snapshot.

These episodes are additional simulation work, never policy-selection input
and never a substitute for the planned final evaluation.
"""
import argparse
import json
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from morl_baselines.multi_policy.capql.capql import Policy
from morl_baselines.single_policy.ser.mo_ppo import MOPPONet
from morl_baselines.single_policy.ser.mosac_continuous_action import MOSACActor

from libmoon.problem.morl.pgmorl import make_pgmorl
from libmoon.solver.morl.capql_baselines import PREFERENCES
from libmoon.solver.morl.policy_metrics import policy_set_metrics


def atomic_json(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def pg_statistics(saved):
    parts = [next(x for x in e if x['kind'] == 'observation') for e in saved['normalizers']]
    counts = np.asarray([x['count'] for x in parts], dtype=np.float64)
    means = np.asarray([x['mean'].numpy() for x in parts], dtype=np.float64)
    variances = np.asarray([x['variance'].numpy() for x in parts], dtype=np.float64)
    weights = counts / counts.sum()
    mean = np.sum(weights[:, None] * means, axis=0)
    variance = np.sum(weights[:, None] * (variances + (means-mean)**2), axis=0)
    return mean, variance


def evaluate(task, policy, weight, method, normalizer=None):
    env = make_pgmorl(task)
    episodes = []
    interaction_count = 0
    for i in range(21):
        deterministic = i == 20
        obs, _ = env.reset(seed=320000 if deterministic else 300000+i)
        if not deterministic:
            torch.manual_seed(310000+i)
        vector = np.zeros(len(weight), dtype=np.float64)
        steps = 0
        while True:
            if normalizer is not None:
                mean, variance = normalizer
                obs = np.clip((obs-mean) / np.sqrt(variance+1e-8), -10, 10)
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                if method == 'capql':
                    w = torch.as_tensor(weight, dtype=torch.float32).unsqueeze(0)
                    action = policy.get_action(x, w) if deterministic else policy.sample(x, w)[0]
                elif method == 'morld':
                    sampled, _, mean_action = policy.get_action(x)
                    action = mean_action if deterministic else sampled
                else:
                    action = policy.actor_mean(x) if deterministic else policy.get_action_and_value(x)[0]
            obs, reward, terminated, truncated, _ = env.step(action.squeeze(0).numpy())
            if not np.isfinite(reward).all():
                raise FloatingPointError('Evaluation produced nonfinite reward')
            vector += reward
            interaction_count += 1
            steps += 1
            if terminated or truncated:
                break
        episodes.append({'return': vector.tolist(), 'length': steps, 'deterministic': deterministic})
    env.close()
    return {'weight': np.asarray(weight).tolist(), 'episodes': episodes,
            'mean_stochastic_return': np.mean([e['return'] for e in episodes[:20]], axis=0).tolist()}, interaction_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['capql', 'pgmorl', 'morld'], required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = Path(args.run)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    state = {'state': 'running', 'method': args.method, 'run': str(run), 'evaluation_interactions': 0}
    atomic_json(out / 'status.json', state)
    try:
        shutil.copyfile(run / 'checkpoint-latest.pt', out / 'snapshot.pt')
        saved = torch.load(out / 'snapshot.pt', map_location='cpu', weights_only=True)
        task = saved['environment'] if args.method == 'capql' else saved['task']
        seed = saved['seed']
        env = make_pgmorl(task)
        rows, total = [], 0
        if args.method == 'capql':
            obs_dim = env.observation_space.shape[0]
            act_dim = env.action_space.shape[0]
            reward_dim = env.unwrapped.reward_dim
            model = Policy(obs_dim, reward_dim, act_dim, env.action_space)
            model.load_state_dict(saved['policy'])
            model.eval()
            models = [(model, p) for p in PREFERENCES[task]]
            normalizer = None
            training_interactions = saved['interactions']
        elif args.method == 'pgmorl':
            models = []
            for p in saved['agents']:
                model = MOPPONet(env.observation_space.shape, env.action_space.shape,
                                 env.unwrapped.reward_dim, [64, 64])
                model.load_state_dict(p['network'])
                model.eval()
                models.append((model, p['np_weights'].numpy()))
            normalizer = pg_statistics(saved)
            training_interactions = saved['ledger']['training_interactions']
        else:
            models = []
            for p in saved['policies']:
                model = MOSACActor(env.observation_space.shape, env.action_space.shape,
                                   env.unwrapped.reward_dim, env.action_space.low, env.action_space.high,
                                   net_arch=[256, 256])
                model.load_state_dict(p['state']['actor_state_dict'])
                model.eval()
                models.append((model, p['state']['weights'].numpy()))
            normalizer = None
            training_interactions = saved['ledger']['training_interactions']
        env.close()
        for model, weight in models:
            row, count = evaluate(task, model, weight, args.method, normalizer)
            rows.append(row)
            total += count
            state.update(evaluation_interactions=total, evaluated_policies=len(rows),
                         snapshot_training_interactions=training_interactions)
            atomic_json(out / 'status.json', state)
        values = [x['mean_stochastic_return'] for x in rows]
        metrics = policy_set_metrics(values, reference=[0.] * len(values[0]))
        result = {'scope': 'intermediate snapshot, not final and not used for training selection',
                  'method': args.method, 'environment': task, 'seed': seed,
                  'snapshot_training_interactions': training_interactions,
                  'additional_evaluation_interactions': total, 'metrics': metrics, 'policies': rows,
                  'elapsed_seconds': time.perf_counter()-started}
        atomic_json(out / 'result.json', result)
        state.update(state='completed', evaluation_interactions=total, elapsed_seconds=result['elapsed_seconds'])
        atomic_json(out / 'status.json', state)
        print(json.dumps(state), flush=True)
    except BaseException as exc:
        state.update(state='failed', exception=repr(exc))
        atomic_json(out / 'status.json', state)
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
