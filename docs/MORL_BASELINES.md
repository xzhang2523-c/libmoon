# Multi-algorithm continuous-control experiments

LibMOON's seven migrated PG-MORL tasks provide vector rewards for published
multi-objective reinforcement-learning methods. The initial comparison uses
`MO-HalfCheetah-v2` and `MO-Hopper-v3`. The same three adapters also route
`MO-Walker2d-v2`, `MO-Ant-v2`, `MO-Hopper-v2`, `MO-Swimmer-v2` and
`MO-Humanoid-v2` through their existing vector-reward contracts. The existing fixed-preference PPO is a
separate method, not the prediction-guided population algorithm.

The integrations in this stage use MORL-Baselines commit
`ee60a9bd16a6a77e4d0a28239925ad349ba9bb38`:

| Method | Implementation and output | Source boundary |
|---|---|---|
| CAPQL | Upstream conditional SAC learner and angle-based preference sampler; one preference-conditioned actor | `libmoon.solver.morl.capql_baselines` provides stepwise training, checkpoints and evaluation. |
| MORL/D | Upstream MOSAC decomposition with a six-policy population and shared replay | `examples/morl_morld_runner.py` retains actor-only archive copies; active policies still share the original replay. Two-objective tasks use PSA weight adaptation; Hopper-v3 uses the upstream example's fixed weights. |
| PG-MORL | Upstream multi-objective PPO population, performance predictor and evolutionary task selection; discrete policy archive | `examples/morl_pgmorl_baselines_runner.py` does not implement the paper's final policy-family analysis and interpolation. The upstream code explicitly identifies this omission. |

The external `morl_baselines`, `mo_gymnasium` and their dependencies are
optional. Use the `morl-baselines` extra in an environment separate from existing
experiments. The base `morl` extra only installs simulator support. The
[installed-method guide](INSTALLED_METHOD_WORKFLOWS.md) documents the Linux/WSL
installation, the upstream compiled dependency, and the PyPI/locked-source
distinction. Current installed entries are:

```bash
python -I -m libmoon.solver.morl.morld_workflow --environment MO-HalfCheetah-v2 --seed 0 --device cpu --output /path/to/new-morld-output
python -I -m libmoon.solver.morl.pgmorl_baselines_workflow --environment MO-Hopper-v3 --seed 0 --device cpu --output /path/to/new-pgmorl-output
python -I -m libmoon.solver.morl.capql_cli --environment MO-HalfCheetah-v2 --seed 0 --device cpu --output /path/to/new-capql-output
```

The source example commands remain compatibility entries. The output directory belongs to one run; an existing run is not silently
overwritten. Runners record individual interaction counts, failures, models and
checkpoints. CAPQL checkpoints include the replay buffer, optimizers, RNG and
MuJoCo state. `CAPQLTraining.evaluate()` uses an independent CPU actor copy,
restores the training RNG and closes its temporary environment on success or
failure. It preserves the live learner's device and module modes, so evaluation
can be followed by another training step or training-checkpoint save. Evaluation
keeps the existing twenty stochastic episodes and separate deterministic episode.
Ant and Humanoid checkpoints also preserve the position caches
read by their reward functions before the next simulator step. Recovery for
these two tasks rejects a checkpoint missing that cache; reconstructing it with
`mj_forward` alone changes the next reward. Other task checkpoint fields are
unchanged. MORL/D checkpoints include the shared replay and policy states;
the local recovery exercise checked two short continuations from the same saved
state, not equality to an uninterrupted formal trajectory. PG-MORL resume has
not yet been independently verified against an uninterrupted trajectory.

The current source writes PG-MORL checkpoint v2, including the selection
environment's NumPy generator. Internal upstream policy evaluation calls
`reset()` without a seed; Humanoid uses that generator for its initial state.
The generator is independent of the PPO and global NumPy generators. Saving
and restoring it preserves the next selection resets at a saved boundary.
This field does not establish complete uninterrupted training equivalence.

The reader still accepts historical v1 states. Training continuation from a
v1 state without selection RNG emits a warning and records
`selection_rng_origin=legacy_missing_at_load`; subsequent v2 saves retain
that provenance instead of inventing the missing historical stream. Loading
such a state for inference does not recover its future selection sequence.
A v2 state missing its required selection field is rejected before restoring
policy weights. Historical frozen runners, results and candidate wheels keep
their original format and qualification scope.

## Comparison contract

The new training repetitions use seeds 0, 1 and 2. The saved PPO repetitions
use 210, 211 and 212; they are not paired initializations with the new methods.
PPO's training budgets are 5,242,880 interactions per HalfCheetah repetition
and 7,340,032 per Hopper-v3 repetition. CAPQL and MORL/D use those numbers as
their *training* budgets. PG-MORL stops on a complete population-iteration
boundary, after 106 and 149 iterations respectively. Those correspond to
5,210,112 and 7,323,648 nominal rollout slots; vector-environment autoresets
can consume a slot without an environment step, so the boundary ledger's
observed training interactions can be smaller.
The original upstream PG-MORL loop can round up by an entire evolution block;
this runner truncates the last block at a completed iteration.

All steps used by algorithm-internal policy evaluation and selection are
counted separately, as are final and intermediate evaluation steps. Total
experimental cost includes all of them. Intermediate evaluations are recorded
in independent directories and never used to select policies or alter training.
Matching the training budgets alone does **not** make total simulation cost
equal. Report costs and any comparison at matched total interaction counts
explicitly, rather than treating raw endpoint results as equal-cost observations.

The final primary evaluation uses 20 stochastic-action episodes per retained
policy, reset seeds 300000–300019 and action seeds 310000–310019; one
mean-action episode uses reset seed 320000. Rewards are the environment's raw
undiscounted objective vectors. Preferences for a fixed-size comparison are
the five HalfCheetah and seven Hopper-v3 preferences used in the existing PPO
report. For population methods, preference selection uses the algorithm's
internal evaluations, before the independent final evaluation. Keep the full
archive results in addition to preference-selected points.

Walker2d, Ant, Hopper-v2, Swimmer and Humanoid use the five positive two-objective weights `(0.1, 0.9)`,
`(0.3, 0.7)`, `(0.5, 0.5)`, `(0.7, 0.3)`, `(0.9, 0.1)`, the existing PPO
evaluation seeds and a candidate training budget of 5,242,880 transitions per
CAPQL/MORL-D repetition. Historical Walker2d PPO repetitions use seeds 231/232/233;
new 0/1/2 repetitions are separately labeled. The other four two-objective
tasks use the same 5,242,880 training-transition budget for CAPQL/MORL-D and
106 complete population iterations for PG-MORL. Routing and finite development
checks do not establish completed full-budget results; consult each run's
terminal and independent acceptance records.

The Python PG-MORL `Runner` accepts optional `algorithm_options` for population
and rollout schedule settings. Supplied options are saved in the checkpoint;
resume rejects a changed schedule. This supports explicitly labeled finite
development exercises without changing the default 80-iteration warmup,
2048-step rollouts, four environments or six-policy population used by the
existing comparison. Interaction counts always come from real environment
steps, including internal selection and terminal evaluation.

PG-MORL's upstream training normalizes and clips observations and rewards.
Evaluation applies pooled training observation statistics while retaining raw
rewards; those statistics are saved alongside archive policies. This adapter
corrects the mismatch between normalized training observations and the
upstream raw-observation evaluation path. The old PPO did not normalize its
observations or rewards.

Execution status, successful evaluation and scientific acceptance are
distinct. The previous 45-policy strict-replay failures remain unresolved; no
new result changes that historical record.

## Budget admission and finite runner checks

Omitting `--budget` selects the existing task default. An explicit zero or
negative budget is rejected before the CLI constructs an environment, network
or output directory. The direct `Runner.train` and CAPQL `run` entries also
reject nonpositive budgets. Positive budgets and the frozen experiment
configurations are unchanged.

PG-MORL reports its nominal PPO rollout slots separately from real training
transitions. With NEXT_STEP vector-environment autoreset, a reset-only slot
does not call the underlying environment's `step`; the interaction ledger
counts actual steps. Selection and final evaluation retain separate counters.
For example, the two-step-horizon test fixture executes 43 real transitions
per 64-slot rollout, not 64.

The finite CPU runner checks execute native MORL/D exchanges and PG-MORL
warmup, prediction-guided selection and evolution. They compare interrupted
boundary recovery with uninterrupted execution, and verify rejection of
changed checkpoint context plus failure recording and environment closure
after a real optimizer update. They are software tests, not extra benchmark
policies. The PG-MORL predictor requires four distinct neighboring performance
observations; a constructor or initial save with a very small population does
not demonstrate a complete evolutionary cycle.
