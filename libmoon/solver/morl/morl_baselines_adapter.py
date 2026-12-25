"""Shared task and evaluation adapters for MORL-Baselines algorithms.

An environment transition is accounted for at the environment boundary, so
selection/evaluation interactions cannot silently become training samples.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch

from libmoon.problem.morl.pgmorl import make_pgmorl
from libmoon.solver.morl.capql_baselines import PREFERENCES


@dataclass
class InteractionLedger:
    training: int = 0
    selection: int = 0
    final_evaluation: int = 0

    def snapshot(self):
        return {"training_interactions": self.training, "selection_interactions": self.selection,
                "final_evaluation_interactions": self.final_evaluation,
                "total_interactions": self.training + self.selection + self.final_evaluation}


class CountedEnv(gym.Wrapper):
    def __init__(self, env, ledger, phase, callback=None):
        super().__init__(env)
        self.ledger = ledger
        self.phase = phase
        self.callback = callback

    def step(self, action):
        result = self.env.step(action)
        setattr(self.ledger, self.phase, getattr(self.ledger, self.phase) + 1)
        if self.callback is not None:
            self.callback(self.ledger)
        return result


_ACTIVE_LEDGER = None
_ACTIVE_CALLBACK = None


def register_libmoon_tasks(ledger, callback=None):
    """Register supported LibMOON tasks for the upstream vector-env factory."""
    global _ACTIVE_LEDGER, _ACTIVE_CALLBACK
    _ACTIVE_LEDGER, _ACTIVE_CALLBACK = ledger, callback
    names = {"MO-HalfCheetah-v2": "LibMOON-HalfCheetah-MO-v0",
             "MO-Hopper-v3": "LibMOON-Hopper3-MO-v0",
             "MO-Walker2d-v2": "LibMOON-Walker2d-MO-v0",
             "MO-Ant-v2": "LibMOON-Ant-MO-v0",
             "MO-Hopper-v2": "LibMOON-Hopper2-MO-v0",
             "MO-Swimmer-v2": "LibMOON-Swimmer-MO-v0",
             "MO-Humanoid-v2": "LibMOON-Humanoid-MO-v0"}
    for task, env_id in names.items():
        if env_id not in gym.registry:
            gym.register(env_id, entry_point="libmoon.solver.morl.morl_baselines_adapter:registered_environment",
                         kwargs={"task": task}, disable_env_checker=True)
    return names


def registered_environment(task, render_mode=None):
    if _ACTIVE_LEDGER is None:
        raise RuntimeError("Call register_libmoon_tasks with a ledger before gym.make")
    # These numerical experiments do not render; the upstream PPO factory
    # requests rgb_array even though its video wrapper is disabled.
    if render_mode not in (None, "rgb_array"):
        raise ValueError(f"Unsupported rendering request {render_mode}")
    return CountedEnv(make_pgmorl(task), _ACTIVE_LEDGER, "training", _ACTIVE_CALLBACK)


def selection_environment(task, ledger):
    return CountedEnv(make_pgmorl(task), ledger, "selection")


def _normalizers(vector_env):
    result = []
    for env in vector_env.envs:
        current = env
        while hasattr(current, "env"):
            if isinstance(current, gym.wrappers.NormalizeObservation):
                result.append(current)
                break
            current = current.env
        else:
            raise RuntimeError("PPO observation normalizer was not found")
    return result


def pooled_observation_stats(vector_env):
    """Pool the running statistics of the synchronous PPO environments."""
    normalizers = _normalizers(vector_env)
    counts = np.asarray([x.obs_rms.count for x in normalizers], dtype=np.float64)
    means = np.asarray([x.obs_rms.mean for x in normalizers], dtype=np.float64)
    variances = np.asarray([x.obs_rms.var for x in normalizers], dtype=np.float64)
    weights = counts / counts.sum()
    mean = np.sum(weights[:, None] * means, axis=0)
    variance = np.sum(weights[:, None] * (variances + (means - mean) ** 2), axis=0)
    return {"mean": mean, "variance": variance, "epsilon": float(normalizers[0].epsilon)}


class NormalizedObservationEvaluation(gym.ObservationWrapper):
    """Use frozen-at-evaluation training observation statistics, with raw rewards."""
    def __init__(self, env, vector_env):
        super().__init__(env)
        self.vector_env = vector_env

    def observation(self, observation):
        stats = pooled_observation_stats(self.vector_env)
        return np.clip((observation - stats["mean"]) / np.sqrt(stats["variance"] + stats["epsilon"]), -10, 10)


class CompactMORLDArchive:
    """MORL/D archive with equivalent nondominance and actor-only snapshots.

    The upstream archive deep-copies each million-transition replay buffer for
    every retained evaluation. MORL/D uses archive evaluations for selection;
    retaining actor snapshots avoids copying replay data that the archive does
    not train on. The active population's shared replay is unchanged.
    """
    def __init__(self):
        self.individuals = []
        self.evaluations = []

    def add(self, candidate, evaluation):
        from morl_baselines.common.pareto import filter_pareto_dominated
        self.evaluations.append(np.asarray(evaluation, dtype=np.float64).copy())
        self.individuals.append({"id": candidate.id, "weights": np.asarray(candidate.weights).copy(),
                                 "actor": copy.deepcopy(candidate.wrapped.actor).cpu()})
        nd = {tuple(x) for x in filter_pareto_dominated(self.evaluations)}
        retained_evaluations, retained_individuals, seen = [], [], set()
        for value, individual in zip(self.evaluations, self.individuals):
            key = tuple(value)
            if key in nd and key not in seen:
                retained_evaluations.append(value)
                retained_individuals.append(individual)
                seen.add(key)
        self.evaluations, self.individuals = retained_evaluations, retained_individuals


def evaluate_mosac(task, seed, archive, ledger):
    """Evaluate retained policies and preference-selected policies with A2 seeds."""
    env = CountedEnv(make_pgmorl(task), ledger, "final_evaluation")
    rows = []
    for snapshot, internal_return in zip(archive.individuals, archive.evaluations):
        actor = snapshot["actor"].cpu().eval()
        episodes = []
        for index in range(21):
            deterministic = index == 20
            obs, _ = env.reset(seed=320000 if deterministic else 300000 + index)
            if not deterministic:
                torch.manual_seed(310000 + index)
            total = np.zeros(len(internal_return), dtype=np.float64)
            steps = 0
            while True:
                with torch.no_grad():
                    x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    sampled, _, mean = actor.get_action(x)
                    action = (mean if deterministic else sampled).squeeze(0).numpy()
                obs, reward, terminated, truncated, _ = env.step(action)
                total += reward
                steps += 1
                if terminated or truncated:
                    break
            episodes.append({"return": total.tolist(), "length": steps, "deterministic": deterministic})
        rows.append({"policy_id": snapshot["id"], "training_weight": snapshot["weights"].tolist(),
                     "selection_discounted_return": internal_return.tolist(), "episodes": episodes,
                     "mean_stochastic_return": np.mean([x["return"] for x in episodes[:20]], axis=0).tolist()})
    env.close()
    choices = []
    for pref in PREFERENCES[task]:
        # Selection uses only the method's already-observed internal evaluations,
        # never the held-out independent episodes above.
        index = int(np.argmax([np.dot(pref, x) for x in archive.evaluations]))
        choices.append({"preference": pref, "archive_index": index,
                        "mean_stochastic_return": rows[index]["mean_stochastic_return"]})
    return {"environment": task, "seed": seed, "archive": rows,
            "preference_choices": choices, **ledger.snapshot()}

