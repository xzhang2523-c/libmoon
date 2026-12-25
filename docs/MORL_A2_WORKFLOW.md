# HalfCheetah two-objective and Hopper three-objective PPO

`libmoon.solver.morl.pgmorl_ppo.PGMorlPPO` trains fixed-preference policies for
`MO-HalfCheetah-v2` and `MO-Hopper-v3` through the explicit MuJoCo3 source-task
migrations. The preserved Swimmer implementation supplies vector GAE, the PPO
clipped objective and exclusive checkpoint saves; its own workflow is unchanged.

HalfCheetah uses observations17/actions6/objectives2. Hopper uses
observations11/actions3/objectives3. Physical actions are
`bias + scale*tanh(latent)`, with actuator bounds read from the locked XML.
Hopper scales are `[2,2,4]`; its action density includes the affine Jacobian.
The actor and vector critic each use two64-unit tanh layers. The preference
weights scalarize vector advantages before scalar normalization and clipping.
Value loss averages all objective heads. Rewards and observations remain raw.

```sh
pip install ".[morl]"
python examples/morl_pgmorl_train.py --environment MO-Hopper-v3 --preference .3333333333333333 .3333333333333333 .3333333333333333 --seed 209 --budget 4096 --stop-after 2048 --checkpoint-every 1 --output results/hopper-prefix
python examples/morl_pgmorl_train.py --resume results/hopper-prefix/update-0004.pt --output results/hopper-resumed
python examples/morl_pgmorl_train.py --evaluate results/hopper-resumed/policy.pt --episodes 2 --eval-mode stochastic --eval-reset-seed 10023 --eval-action-seed 20023 --output results/hopper-evaluation
```

The default rollout is2 environments x256 steps, with4 PPO epochs and64-sample
minibatches. Gamma=.99, lambda=.95, clip=.2, Adam lr=.0003/eps=1e-5,
value coefficient=.5, entropy coefficient=0 and gradient norm limit=.5.
`--budget` counts every environment transition, including all workers, and must
be a multiple of the rollout size. Recovery retains that total budget and all
configuration. No wall-clock termination or automatic retry is installed.

Completed update boundaries save model/Adam/sampler RNG, MuJoCo integration
and warm-start state, environment RNG, TimeLimit, observations, partial returns
and counters. Recovery requires the same implementation, XML and numerical
backend. Exported policy bundles carry independent inference probes; CPU reload
checks FP32 outputs with atol2e-6/rtol2e-5, separately from exact same-backend
training recovery.

The source tasks reset to deterministic initial states. Under mean actions,
different reset seeds repeat the same episode. The new stochastic evaluation
mode instead fixes independent action-sampling seeds and reports the learned
stochastic policy's raw expected returns. Mean-action evaluation is a distinct
secondary statistic. This differs from the pinned PG-MORL
[deterministic evaluation](https://github.com/mit-gfx/PGMORL/blob/71fd9ac1128ca129de4a7c8725d5f650e329379f/morl/mopg.py);
the workflow is a PPO application rather than its full population algorithm
or an equivalent paper evaluation.

`policy_set_metrics(vectors, reference=...)` accepts one training seed's mean
maximization returns. It reports exact-row-deduplicated nondominated points,
hypervolume after negating both returns and reference, and PG-MORL's sum of
squared adjacent per-axis gaps divided by n-1. Sparsity is null for fewer than
two points. The reference is fixed before formal evaluation; raw negative
returns remain in the report even when they contribute zero HV. No true-front
coverage or IGD is inferred. Separate environments and training seeds retain
separate policy sets.

The archive filter also differs: the original PG-MORL code excludes vectors
with negative coordinates, while this workflow retains them for raw
nondomination and sparsity. HV contribution still uses the fixed reference.
Thus using the same sparsity formula does not imply an identical complete
paper metric pipeline.

The 2026-10-24 development candidate passed real CPU/CUDA update, fresh-process
full-state continuation and CPU inference-probe checks on both environments.
Measured single-worker throughput was1888.67/630.29 transitions per second
(CPU/A100) for HalfCheetah and1839.63/586.70 for Hopper. Eight single-thread CPU
workers measured14559.95 aggregate transitions per second. The separately bound
formal application subsequently completed all36 policies on CPU:15 HalfCheetah
and21 Hopper, using training seeds210/211/212 and the fixed5/7-preference grids.
Each policy completed1,048,576 transitions,2048 rollout/PPO updates and65,536
Adam steps.

The2026-10-24 scientific acceptance checked all73,728 update rows and576
checkpoints, the six paired initial models, matching sampling RNG states,
final policy identities,36 fresh-process CPU full-state loads and policy
inference probes. Independent CPU replay reproduced all720 stochastic-policy
and36 mean-action evaluation episodes exactly, including return vectors,
episode lengths and action hashes. The separate audit used290,069 evaluation
interactions and zero training updates. All36 passed; the earlier zero-update
initialization preflight failure remains in its original record.

Primary evaluation uses20 stochastic episodes per policy and fixed zero
references. Each training seed forms its own set. Across the three seeds,
HalfCheetah HV is4,304,297.49±418,968.27 and sparsity846,954.74±259,599.41;
Hopper HV is2,131,536,391.61±567,187,615.45 and
sparsity683,810.14±216,928.79 (sample SD). Independent box-union HV and
coordinate-gap sparsity agree with the frozen wheel within floating-point
roundoff. Five Hopper policies have negative coordinates in their primary
mean return vectors; these remain in the data and nondomination calculation.
Mean-action results are separate and do not replace stochastic-policy results.
This verifies the fixed-protocol application, without a convergence, superiority
or full PG-MORL reproduction claim. See [evaluation results](EVALUATION_RESULTS.md)
and [version evidence](CURRENT_SOFTWARE_EVIDENCE.md) for the evidence boundary.

The subsequent candidate adds separately qualified Ant/Walker2d development
training routes and Ant's reward-cache checkpoint state. See the
[Ant/Walker workflow](MORL_ANT_WALKER_WORKFLOW.md). Its new wheel and finite
results remain separate from the frozen36-policy A2 study above.
