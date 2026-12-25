# Ant and Walker2d fixed-preference PPO

The source snapshot and unpublished candidate wheel from2026-10-24 support
`MO-Ant-v2` and `MO-Walker2d-v2` through the same public preference-PPO entry
as HalfCheetah and Hopper-3. Obtain the example from the matching source
snapshot; the public PyPI release is a separately versioned artifact.

| Task migration | Observations / actions / objectives | Objective order | Episode limit |
|---|---|---|---|
| `MO-Ant-v2` |27 /8 /2 | x velocity plus alive/control, y velocity plus alive/control |500 |
| `MO-Walker2d-v2` |17 /6 /2 | forward velocity plus alive, energy return plus alive |500 |

These retain the pinned PG-MORL source-task definitions and bundled XML in
Gymnasium1.2.3 / MuJoCo3.3.7. Ant's objectives are x/y motion with the shared
term `1 - 0.5*sum(action**2)`; they are not the modern default three-objective
Ant task. Source commit is`71fd9ac1128ca129de4a7c8725d5f650e329379f`.
Rewards, observations, resets, termination formulas and action bounds are
unchanged from the previously qualified seven-environment adapter.

Install the matching source or local wheel with the`morl`extra. A finite
CUDA train/save/resume/CPU-evaluate workflow is:

```sh
pip install ".[morl]"
python examples/morl_pgmorl_train.py --environment MO-Ant-v2 --preference .5 .5 --seed 230 --budget 6144 --stop-after 1024 --checkpoint-every 1 --device cuda --output results/ant-prefix
python examples/morl_pgmorl_train.py --resume results/ant-prefix/update-0002.pt --device cuda --output results/ant-resumed
python examples/morl_pgmorl_train.py --evaluate results/ant-resumed/policy.pt --episodes 2 --eval-mode stochastic --eval-reset-seed 410230 --eval-action-seed 420230 --device cpu --output results/ant-evaluation
```

Select`MO-Walker2d-v2`and new output directories for Walker2d. Resume keeps
the saved configuration, total transition budget, source/runtime identity
and numerical backend. Evaluation loads the inference policy independently
on CPU and performs no training update. Output directories are exclusive;
there is no wall-clock termination or automatic restart.

The actor and vector critic each use two64-unit tanh layers. The finite
profile used2 environments ×256 steps,4 PPO epochs, minibatch64, gamma.99,
lambda.95, clip.2 and Adam lr.0003/eps1e-5. One update counts512 actual
environment transitions and32 Adam steps. Physical actions use the locked
actuator bounds. The unchanged PPO update equation is shared with the
earlier A2 implementation.

Ant checkpoints additionally save the cached torso position read by the
next reward. MuJoCo's integration vector does not capture this reward input:
`mj_forward` recomputes the body position at the integrated state. An initial
restore test exposed a1.10e-6 cache discrepancy and different subsequent
training states. Restoring the original cache gives exact continuation while
preserving reward and physics semantics. The failed pre-fix test and the
controlled diagnosis remain in the development evidence.

All four CPU/CUDA development paths completed12 updates plus a separate
two-update fresh-process recovery control. Main paths start from explicitly
paired zero-update tensors. The complete continued state agrees with the
uninterrupted update4 state, excluding timing fields only. Each final policy
passed CPU probes at the existing atol2e-6/rtol2e-5 and two stochastic CPU
evaluation episodes. These are development checks from one seed and one
preference, without formal policy-quality or convergence claims.

| Task | CPU transitions/s | A100 transitions/s | CPU / A100 |
|---|---:|---:|---:|
| Ant two-objective |1244.56 |537.87 |2.314 |
| Walker2d two-objective |1634.23 |579.07 |2.822 |

Rates use the last10 of12 complete updates; model construction and import
time are excluded. The profile ran on the existing two-A100 development
instance with one CPU thread per process. These measurements support CPU
execution for the tested small-network recipe. Other networks or environment
batching require their own measurement.

The new wheel SHA256 is
`cd182796b767e06adb07d41a0d3e13beb77ff754f21ee28ac198b2d100f64a71`.
Older A2 policies retain their original source/runtime checks and must be
loaded with their frozen candidate, rather than rewriting their identity.
The finite development qualification itself launched no formal training. A
separately authorized30-policy panel subsequently started on2026-10-24: five
preferences per environment, training seeds231/232/233,1,048,576 transitions per
policy and26 single-thread CPU workers. All first26 real updates passed the
startup model/RNG checks. All30 policies later completed scientific acceptance: 31,457,280 training transitions, 480 complete checkpoints, 30 fresh CPU full-state loads and exact independent replay of all630 final episodes. The development measurements above retain their resource-profiling scope.


The fixed origin-reference primary HV mean +/- sample SD across three training
seeds is 1,843,171.43 +/- 77,720.24 for Ant and 1,737,910.56 +/- 242,340.41 for
Walker2d. Corresponding sparsity is 457,144.06 +/- 163,753.57 and
558,272.95 +/- 368,756.49. Each seed's set contains its own five final policies;
training seeds and environments are not pooled. These are raw reward scales,
with no cross-task ranking, true-front coverage or convergence guarantee.
The terminal evidence summary
identifies the original wheel and frozen protocol. Older policies must still be
loaded using their bound runtime, including the original implementation hash.
