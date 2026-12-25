# Supervised image method adapters

The MultiMNIST and known-task CIFAR20 trainers accept the same eight method
aliases: `ls`, `mgda`, `pcgrad`, `famo`, `fairgrad`, `cagrad`, `nashmtl`
(`nash_mtl` is also accepted), and `sdmgrad`. The task losses are mean
cross-entropies. Model Adam configuration is independent of method internals.
Prediction bundles contain architecture and inference state; epoch checkpoints
also contain the model optimizer, method state, counters, and random streams.

```python
from libmoon.model.multimnist_training import MultiMNISTTrainer
from libmoon.model.cifar100_training import CIFAR100Trainer

two_task = MultiMNISTTrainer('fairgrad', seed=0, device='cpu')
twenty_task = CIFAR100Trainer('nashmtl', seed=0, device='cpu')
three_sample = CIFAR100Trainer('sdmgrad', seed=0, device='cpu')
```

These constructors do not download data or start training. For CUDA use an
explicit device such as `cuda:0`; independent runs can expose one GPU each.
The caller binds data, initial weights, numerical backend and complete epochs.
The same seed alone does not establish paired initialization and input order.

## Gradient and private-head semantics

| Method | Shared update | Private heads |
| --- | --- | --- |
| LS | Equal-weight mean of task CE | Equal task weight |
| Shared-parameter MGDA | Existing shared-gradient MGDA coefficients | Same coefficients multiply own task CE |
| PCGrad | Sum of projected shared task gradients | Raw own task CE |
| FAMO | Weighted log-loss and shared-only clipping | Own weighted log-loss gradient |
| FairGrad | Raw-Gram least squares, task-count scaling, shared-only clipping | Raw own task CE |
| CAGrad | Supervised author direction with task-count scaling | Raw own task CE |
| Nash-MTL | Author coefficients and shared-only clipping | Coefficient-weighted own task CE |
| SDMGrad independent/pooled adapter | Three-sample projected momentum rule, task-count scaling, shared-only clipping | Sum of raw own-task CE gradients from all three samples |

FairGrad's MultiMNIST route reuses the existing supervised core with two tasks,
alpha=1 and shared clipping norm=1. It does not use the author's RL optimizer.

## Nash-MTL

The source is `AvivNavon/nash-mtl`, commit
`cce18403ef5557a6b30f4ba43b896117107d6902`, `methods/weight_methods.py`.
The MIT notice is in `libmoon/third_party/NashMTL-LICENSE.txt`.

`NashMTLCore` retains Frobenius Gram normalization, the finite CCCP objective,
20 outer iterations, coefficient-update frequency=1, source stopping rules and
shared clipping norm=1. Coefficients are not simplex weights. The weighted
scalar loss also scales private heads. The author and compatibility policies
use ECOS; explicit v7/v8 numerical policies use CVXOPT with original-unit
certificates. See [numerical policies](NASH_NUMERICAL_POLICIES.md) for saved
identities and the retained late v7 failure. ECOS remains a package dependency;
no implicit alternate backend is selected after failure.

The default numerical policy is `soc_domain_safe`, with an explicit v2 identity.
After task gradients change, the previous coefficients can give a nonpositive
current Gram product. The log linearization is undefined there; the legacy rule
can report an unbounded subproblem and retain stale weights without a solver
exception. V2 finds a strictly positive current-domain start when needed and
uses an equivalent, diagonally equilibrated rotated second-order cone form:
`u*v >= 1, u,v > 0` is `norm([2,u-v]) <= u+v`. This preserves the original CCCP
subproblem, rather than changing it to simplex weights or another task objective.

Each solved subproblem must have optimal status, satisfy the original primal
constraints, and pass dual feasibility, stationarity and duality-gap checks.
The added certificate tolerance is `1e-7`; ECOS absolute, relative and feasibility
tolerances are tightened to `1e-10`, with its original 100-iteration budget.
At the source stopping condition, the previous iterate is returned only if it
is feasible; otherwise the latest certified iterate is used. Unsolved or
uncertified steps raise before model backward/update. A zero task gradient or
absence of a strict common direction remains an explicit failure.

For historical source behavior, use `numerical_policy='author'` on the core,
or `nash_numerical_policy='author'` on either trainer. That path retains the
previous-iterate fallback and v1 checkpoint identity. V1 and v2 checkpoints
cannot be silently interchanged. V2 changes finite trajectories when the source
linearization is invalid; it is not an unedited author-trajectory reproduction.
Twenty CCCP iterations do not certify convergence to the exact Nash root.

The explicit v8 `log_cvxopt_equilibrated` policy repaired the retained CIFAR
epoch91 numerical counterexample using equivalent diagonal coordinates and a
strictly feasible solver start while preserving the CCCP point and original
certificate thresholds. A completed historical seed2 uses90 epochs of v7
followed by10 of v8. It does not establish a pure-v8 three-seed result.

The checkpoint contains the previous coefficients with their dtype, normalization
factor, update schedule, exception count and, in v2, domain-initialization and
nonoptimal-solve counters. A fresh process reconstructs the CVXPY problem.
No opaque solver object or arbitrary pickle is required. The regression tests
include an analytically unbounded legacy linearization and refusal before model
updates on a failed solve.

## SDMGrad independent/pooled adapter

The source is `OptMN-Lab/SDMGrad`, commit
`8333f9ec8b2194949d9d6079606dde617a5e2d6d`, with lambda=0.3 from the
supervised `run.sh`. The MIT notice is in `SDMGrad-LICENSE.txt`.
The adapter uses three losses per task: a primary batch and two independently
sampled auxiliary batches. It retains 20 projected SGD iterations, inner lr=10,
momentum=0.5, simplex-weight warm start, and momentum reset at each model update.
The two auxiliary estimates are reused during those inner iterations as in the
supervised code. This is distinct from the paper's resampling at every inner
iteration and from SDMGrad-OS.

Two source issues are explicit:

1. The supervised author's `[tensor] * 3` aliases all gradient buffers. Collecting
   the final auxiliary sample overwrites the primary and first auxiliary
   matrices. This adapter allocates independent storage.
2. After separating the samples, the source scale
   `mean(sqrt(diag(J1 @ J2.T) + 1e-4))` can be undefined for negative cross inner
   products. The default scale uses positive pooled self norms instead:

   `s = mean(sqrt((diag(J1 @ J1.T) + diag(J2 @ J2.T))/2 + 1e-4))`.

The signed cross Gram remains `J1 @ J2.T / s**2`; it is not clipped or replaced
by a self Gram. For identical auxiliary gradients the scale reduces to the
source expression. Finite inner-loop trajectories can change with this explicit
normalization adaptation. The default identity is
`sdmgrad_three_sample_pooled_norm_fp64_core_shared_clip.v2`.
The source scale remains selectable on `SDMGradCore` with
`gram_normalization='author_cross_diagonal'` and rejects an undefined scale.
The corrected default is not an unedited author-trajectory reproduction.

The model, activations, task gradients and returned direction remain FP32.
The Gram, scale and 20 coefficient iterations use float64. This addresses
FP32 reduction differences that can amplify during the projected momentum
iteration: two retained twenty-task inputs differed from an independent NumPy
trajectory by more than the existing `2e-5` tolerance. The repaired numerical
path uses the same lambda, inner lr, momentum, iteration count and projection,
and is checked against independent float64 equations under that original gate.
Projection alone cannot correct error accumulated earlier in the trajectory.

Use `core_precision='author_float32'` on `SDMGradCore`, or
`sdmgrad_core_precision='author_float32'` on either trainer, to read the prior
v1 checkpoint and retain its numerical configuration. The default saves v2
float64 coefficient state; checkpoints cannot silently cross precision modes.
Previous v1 GPU qualification does not qualify the repaired v2 execution.

Primary epoch order is unchanged. Two separate PCG64 streams draw uniform
auxiliary subsets without replacement within each batch; CIFAR also keeps two
separate augmentation RNGs. All auxiliary states and counters are checkpointed.
Each primary model update consumes three batch equivalents and performs three
forwards and three task-Jacobian collections. Report primary visits, auxiliary
visits and total visits separately when comparing fixed update budgets.

## Recovery and numerical checks

Restore epoch boundaries with the same method configuration, data identity and
numerical backend. `load_checkpoint(..., expected_context=...)` validates the
context and method state. Nash coefficients and SDM simplex weights and
auxiliary sampling/augmentation state are restored with the model Adam state.
Different method configurations cannot share a training checkpoint.

Retained Windows CPU checks using a CUDA-enabled Torch2.6 wheel encountered
native access violations in autograd and process waiting. Disabling oneDNN
allowed the same saved-state VJPs to complete, but did not resolve every process
failure. Use an independent CPU-only wheel for CPU qualification and record its
convolution backend. These observations do not establish a general cause or a
library-wide backend fix. GPU cuDNN and numerical acceptance thresholds are
independent of this CPU environment choice.

A Linux Torch 2.6 CPU-only reference also reproduced a process-level floating
point exception with NNPACK enabled and oneDNN disabled on a random
`(256, 1, 36, 36)` convolution input. Disabling NNPACK allowed the same input
and a saved MultiMNIST bundle to complete under the existing logits, CE and
correct-count gates. The independent CPU harness records both backend flags;
this does not change the CUDA training configuration.

An independent CPU prediction check is separate from exact training-state
continuation. Cross-backend trajectories can diverge from floating-point
rounding even when a source-equivalent core check passes. Report the scope of
each check and retain actual failures; do not treat finite development training
as a completed three-seed method comparison.
