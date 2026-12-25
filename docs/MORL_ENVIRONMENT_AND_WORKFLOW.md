# Swimmer vector-reward rollout

The separate [HalfCheetah/Hopper PPO workflow](MORL_A2_WORKFLOW.md) supports the
two A2 source-task migrations, physical actuator ranges and stochastic-policy
evaluation. The Swimmer model, checkpoint and existing result identities below
retain their original implementation.

The optional CPU simulator entry point is
`libmoon.problem.morl.swimmer.make_swimmer()`, identity
`libmoon.swimmer_gymnasium_v5_vector.v1`. Install the `morl` extra from the same
source version; its pinned dependencies are Gymnasium 1.2.3 and MuJoCo 3.3.7.
Base library users do not need these dependencies. No rendering, policy training
or GPU is needed for this workflow.

```sh
pip install -e ".[morl]"
python examples/morl_swimmer_rollout.py --seed 23 --episodes 2 --output results/swimmer
python examples/morl_swimmer_rollout.py --seed 23 --episodes 2 --replay results/swimmer/trajectory.npz --output results/swimmer-replay
```

The example saves raw actions, observations, two-component rewards, termination
flags, episode vector returns, dependency versions and a trajectory hash. Replay
must use the original seed and episode count; array equality verifies the whole
saved trajectory in the current backend. It is not a trained policy or an
arbitrary mid-episode training recovery capability.

## Explicit environment contract

Observation shape 8, action shape 2, actions clipped to [-1,1], frame skip 4.
Reward is `[x_velocity, -sum(applied_action**2)]`, both maximized. Each episode
uses a 500-transition TimeLimit, Gymnasium reset noise scale 0.1, no observation
or reward normalization, and undiscounted vector returns. The environment has
no natural terminal event in this workflow; the time limit is `truncated=True`,
not `terminated=True`. The PPO trainer below bootstraps the final observation
at truncation and stops GAE across each reset.

The reward follows the modern
[MO-Gymnasium Swimmer source](https://github.com/Farama-Foundation/MO-Gymnasium/blob/0de7086e0c8227f5c9b874d493661d7a8ac539ee/mo_gymnasium/envs/mujoco/swimmer_v5.py).
The adapter retains float64 rewards for the numerical check; that source casts
the vector to float32. The rollout uses Gymnasium's installed XML asset and is
explicitly separate from PG-MORL 2020.

## Author environment source lock

[PG-MORL](https://github.com/mit-gfx/PGMORL/tree/71fd9ac1128ca129de4a7c8725d5f650e329379f)
is locked at `71fd9ac1128ca129de4a7c8725d5f650e329379f`, with its MIT notice retained
in the source snapshot and packaged third-party notices. The optional public
factory `libmoon.problem.morl.pgmorl.make_pgmorl(name)` now exposes all seven
source-defined tasks on Gymnasium 1.2.3 / MuJoCo 3.3.7. Each has a distinct
`libmoon.pgmorl_mujoco3.<source-task>.v1` identity.

| Author ID | Objectives | Source horizon | Runtime in this stage |
|---|---|---:|---|
| MO-HalfCheetah-v2 | Speed, energy | 500 | Named MuJoCo 3 migration, finite checks |
| MO-Hopper-v2 | Speed, jump | 500 | Named MuJoCo 3 migration, finite checks |
| MO-Swimmer-v2 | Speed, energy | 500 | Source-task migration; separate from modern Swimmer below |
| MO-Ant-v2 | X speed, Y speed | 500 | Two-objective source-task migration |
| MO-Walker2d-v2 | Speed, energy | 500 | Named MuJoCo 3 migration, finite checks |
| MO-Humanoid-v2 | Speed, energy | 1000 | Named MuJoCo 3 migration, finite checks |
| MO-Hopper-v3 | Speed, jump, energy | 500 | Three-objective source-task migration |

```sh
python examples/morl_environments.py --list
python examples/morl_environments.py --seeds 207 208 --output results/seven-environments
```

The factory returns five-item Gymnasium steps with the raw vector in the reward
slot and in `info['obj']`. `info['scalar_reward']` retains the original scalar
return. The pinned Hopper-v3 function raises `NameError` at its undefined scalar
`reward`; this was executed on a saved real MuJoCo transition fixture. Its
migration replaces that scalar slot with neutral zero while retaining all three
objectives and the original termination formula. This does not execute or
qualify the old mujoco-py binary.

The original six XMLs are retained with hashes beside their runtime assets.
Hopper/Walker2d global coordinates were converted with MuJoCo 2.3.3's compiler
and `mj_saveLastXML`, as required by the
[MuJoCo migration guidance](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#compiler-coordinate).
Walker2d's joint limits retain source precision after degree/radian conversion.
Swimmer's removed `collision="predefined"` setting, with no explicit contact
pairs in its source, becomes disabled contact. Gear, fluid parameters, objective
constants, action ranges, source reset formulas and horizons remain explicit.
Modern simulator/seed/force-refresh semantics retain a separate identity.
Two reset seeds per task completed a total of 2767 transitions; early terminations
were retained. Fourteen additional source-contract steps verify observations,
reward order and termination. None is a seven-environment policy-training study.

Important Swimmer differences: PG-MORL uses `0.3 - .15*sum(action**2)` for energy,
deterministic initial reset, old MuJoCo 2.0, and actuator gear 300. Gymnasium's
installed asset uses gear 150 and different collision attributes. The XML diff
is retained. These environments must not share a benchmark identity or inherit
the old paper's HV/SP acceptance numbers. No legacy XML or reward was silently
patched into the existing modern workflow. The fixed-preference training below
continues using `libmoon.swimmer_gymnasium_v5_vector.v1`.

## Fixed-preference policy training

`libmoon.solver.morl.ppo.PreferencePPO` supplies the complete modern Swimmer path:
vector rewards, fixed-preference PPO, a two-output value critic, training state
checkpoints, portable policy bundles and independent vector-return evaluation.
It independently implements the clipped objective in
[PPO](https://arxiv.org/abs/1707.06347v2). The pinned PG-MORL vector-critic PPO is a
design reference; its population selection and prediction mechanism are outside
this workflow.

```sh
pip install -e ".[morl]"
python examples/morl_swimmer_train.py --preference .25 .75 --updates 2 --n-envs 1 --rollout-steps 256 --output results/swimmer-energy-prefix
python examples/morl_swimmer_train.py --resume results/swimmer-energy-prefix/update-0002.pt --updates 2 --output results/swimmer-energy-continued
python examples/morl_swimmer_train.py --preference .75 .25 --updates 4 --n-envs 1 --rollout-steps 256 --output results/swimmer-speed
python examples/morl_swimmer_train.py --evaluate results/swimmer-energy-continued/policy.pt results/swimmer-speed/policy.pt --eval-episodes 3 --output results/swimmer-policy-set
```

Use `--device cuda` for GPU policy updates. MuJoCo simulation stays on the CPU;
the current sampler steps its environments synchronously. The output records
environment stepping/reset, other rollout costs, advantage processing and
optimization time separately. GPU throughput and suitable parallel
environment counts must be measured on the target machine.

`--updates` counts additional complete rollout/PPO cycles. The default cycle is
2 environments x 128 transitions, four PPO epochs and minibatches of at most 64.
The last minibatch is retained. Output paths must be new. Resume configuration
comes from the checkpoint; it does not silently change the saved preference or
sampling budget. No automatic retry or time-triggered termination is installed.

The policy uses separate 64/64 tanh actor and vector-critic networks, a learned
diagonal Normal scale initially exp(-.5), and tanh-squashed actions with the
transformation correction in the log probability. Observations and rewards are
not normalized. Defaults: gamma .99, GAE lambda .95, PPO clip .2, Adam learning
rate 3e-4 and epsilon 1e-5, value coefficient .5, gradient norm limit .5, and
entropy coefficient zero. The optional entropy term is explicitly the latent
Normal entropy. Value loss is mean squared error over both objective heads,
without value clipping. Value/entropy losses are auxiliary training terms.

Vector GAE bootstraps a TimeLimit truncation using V(final observation), sets
bootstrap to zero for a true termination, and stops the recursion at either
ending before reset. The fixed preference scalarizes vector advantages first;
the resulting scalar advantages are standardized using population standard
deviation, then PPO clipping is applied. These conventions are part of this
workflow identity, not a claim of exact author experiment configuration.

## Training recovery and independent evaluation

Only completed rollout/update boundaries can be saved. A training checkpoint
contains model and Adam state, sampler RNG, observation and partial episode
returns, counters, MuJoCo integration state, environment RNG and elapsed
TimeLimit steps. Recovery rebuilds derived simulator caches and restores the
integration fields, including warm-start state. A partially collected rollout
or partially applied PPO update must be discarded by explicitly loading the
last complete checkpoint; there is no automatic recovery. Same-backend recovery
requires matching Torch, NumPy, Gymnasium, MuJoCo and XML identities.

The standalone `policy.pt` is for inference, not training recovery. Evaluation
creates new environments with its own fixed seeds, uses tanh(mean) actions and
reports undiscounted raw vector returns. Multiple policies use the same evaluation
seed list and produce mean vectors and a maximization nondominated subset.
Evaluation episodes are not independent training seeds. No HV is reported
without a separately specified reference point.

Finite real CPU checks cover a partial-episode restore crossing the 500-step
reset, full training state equality and independent policy reload. They establish
the user workflow, not policy quality, convergence or a PG-MORL benchmark result.
The separate four-A100 development job completed both MORL paths: preferences
`[.25,.75]` and `[.75,.25]`, each with 8 rollout updates, 4096 training transitions
and 256 optimizer steps. Each restored full state in a fresh CUDA process after
the first update, then completed GPU and CPU evaluation with three episodes each.
These results are retained and reused. The combined job failed because its two
independent FairGrad slots lacked a paired-initialization file; that packaging
failure does not erase the successful MORL paths. Later FairGrad repair runs
performed zero new MORL training or evaluation. The [version table](CURRENT_SOFTWARE_EVIDENCE.md)
records the wheel and development evidence separately from formal acceptance.

## Two-preference 131072-transition development run

The 2026-10-24 pilot uses training seed209, two environments, 256 steps per
rollout and 256 PPO updates per policy. Each policy therefore receives exactly
131072 training transitions and 8192 optimizer steps. The default network and
PPO coefficients above are retained. The initial models match across the two
preferences. After 128 updates, a fresh process loads the complete state and
continues the remaining 128; parent checkpoints remain unchanged.

One warmup plus five measured updates gave 1881.23 training transitions/second
on CPU Torch2.6.0+cpu and 593.59 on A100 Torch2.6.0+cu124 for this small synchronous
configuration. CPU model updates were also faster (395.77 vs177.50 optimizer
steps/second). The pilot used two single-thread CPU processes on that basis.
Each complete update loop took about70 seconds, excluding import/checkpoint
and evaluation overhead. These measurements apply to this configuration.

Each final policy was evaluated in a fresh process on reset seeds10023--10027,
five episodes /2500 transitions. Raw objective-return means were
`[36.1513921,-1.6944574]` for preference `[.25,.75]` and
`[39.5711818,-6.5570382]` for `[.75,.25]`. The speed-weighted policy had greater
forward return and greater squared-action cost in this pilot. These are one
development training seed's observations, without formal HV or a convergence
claim. Total primary training262144 and evaluation5000 transitions are distinct
from profiling, environment checks and the earlier successful CUDA evidence.


## Source-task Swimmer training

All seven task IDs now have a fixed-preference PPO route in the current
unpublished source snapshot. The new [source Swimmer workflow](MORL_SOURCE_SWIMMER_WORKFLOW.md)
has paired finite CPU/CUDA, exact recovery and independent CPU evaluation
evidence. Its task definition is distinct from the modern Swimmer results above.
See [Ant/Walker](MORL_ANT_WALKER_WORKFLOW.md) and [Humanoid/Hopper2](MORL_HUMANOID_HOPPER2_WORKFLOW.md)
for their separately versioned training evidence. Seven callable training
routes do not imply a completed seven-environment formal performance benchmark.
