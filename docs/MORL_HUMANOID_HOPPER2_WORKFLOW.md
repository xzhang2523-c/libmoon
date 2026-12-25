# Humanoid and two-objective Hopper preference PPO

The matching source snapshot supports finite training, complete rollout-boundary
recovery and independent policy evaluation for `MO-Humanoid-v2` and
`MO-Hopper-v2`. These use the existing fixed-preference PPO implementation.
Swimmer has a separate public trainer; the other six source tasks use
`examples/morl_pgmorl_train.py`.

| Source-task migration | Observations / actions / objectives | Vector objective order | Episode limit |
|---|---|---|---|
| `MO-Humanoid-v2` | 376 / 17 / 2 | speed plus alive; energy plus alive | 1000 |
| `MO-Hopper-v2` | 11 / 3 / 2 | speed plus alive/control; jump plus alive/control | 500 |

The source is PG-MORL commit
`71fd9ac1128ca129de4a7c8725d5f650e329379f`, with its bundled XML, reward order,
reset and termination rules. The explicit environment identity names the
Gymnasium 1.2.3 / MuJoCo 3.3.7 migration. It does not assert legacy
`mujoco-py` binary equivalence or reproduce PG-MORL's population algorithm.
`MO-Hopper-v2` is the two-objective source task; `MO-Hopper-v3` is the
separately supported three-objective task.

Install this source or its matching local wheel with the `morl` extra. Use
exclusive output directories:

```sh
pip install ".[morl]"
python examples/morl_pgmorl_train.py --environment MO-Humanoid-v2 --preference .5 .5 --seed 250 --budget 6144 --stop-after 1024 --checkpoint-every 1 --device cuda --output results/humanoid-prefix
python examples/morl_pgmorl_train.py --resume results/humanoid-prefix/update-0002.pt --device cuda --output results/humanoid-resumed
python examples/morl_pgmorl_train.py --evaluate results/humanoid-resumed/policy.pt --episodes 2 --eval-mode stochastic --eval-reset-seed 520250 --eval-action-seed 530250 --device cpu --output results/humanoid-evaluation
```

Select `MO-Hopper-v2` and new output directories for Hopper. CPU training uses
`--device cpu`; the model and simulation recipe are unchanged. The default
actor and vector critic each have two 64-unit tanh layers, with a diagonal
Normal policy and physical actuator-range tanh transform. Two environments
times 256 steps give 512 transitions per update, followed by four PPO epochs
of minibatches of 64. The finite training budget counts every environment
worker. No wall-clock termination or automatic restart is provided.

Recovery retains the source/runtime identity, XML, numerical backend, model,
Adam state, policy/shuffle RNG, simulator integration state, reset RNG,
TimeLimit counters, observations, partial episode returns and update history.
Humanoid also saves the post-step body center-of-mass position cache read by
the next reward. MuJoCo's integration vector does not capture this cached
reward input: `mj_forward` recomputes it at the integrated qpos. The cache is
restored after `mj_forward`; reward and physics definitions are unchanged.
Policies saved with earlier frozen candidates keep those candidates' loaders.

Humanoid resets perturb qpos and qvel uniformly by .01, as specified by its
source task. Its `reset_is_deterministic` evaluation field is false. Fixed reset
and action seeds reproduce an evaluation, while different reset seeds may
produce different mean-action trajectories. Hopper resets to its fixed initial
state; mean actions remove policy sampling randomness. Evaluation records
raw undiscounted vector returns, actual transitions, reset/action seeds and
CPU inference-probe errors; evaluation performs no optimizer update.

The new route tests check both dimensions, finite real updates, exact complete
state reload and continuation, and repeatable independent evaluation.
All four development paths completed 12 updates / 6144 transitions each. Each
also passed a new-process update-2-to-update-4 recovery control, comparing the
entire continued state and history while excluding only five timing fields.
The four final policies passed CPU inference probes at the existing
atol 2e-6 / rtol 2e-5 and two stochastic plus one mean-action episode each.
The development paths used 28672 training transitions including recovery
suffixes; independent final evaluation used 625 transitions.

| Task | CPU transitions/s | RTX 4060 Laptop transitions/s | CPU / GPU |
|---|---:|---:|---:|
| Hopper-2 | 1047.12 | 334.66 | 3.13 |
| Humanoid | 599.65 | 276.92 | 2.17 |

The last ten of twelve complete updates are timed, with two warmup updates
excluded. CPU and CUDA use Torch 2.6.0+cu124, NumPy 1.26.4 and the same fixed
initial tensors and sampler streams, one CPU thread per process, FP32 and
TF32 disabled. The small synchronous network has low GPU occupancy; these
measurements favor CPU for this recipe. Import, checkpoint and evaluation
overhead are outside the tabulated update rate. Other networks or batching
need their own measurement.

Cross-backend training states are recorded separately from same-backend
recovery. At update 12 the maximum CPU/CUDA parameter difference is 9.24e-7
for Hopper and .02063 for Humanoid. All 24 paired sampler-boundary checks
match, but the Humanoid trajectories differ. No cross-backend trajectory
equivalence is established, and no additional experiment isolates the
amplification mechanism. CPU reload of each individual final policy still
passes its saved probes (largest absolute probe error 9.54e-7). A short
development workflow does not establish policy quality, convergence, or a
formal seven-environment performance panel.
