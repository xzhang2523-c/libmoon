# Box-constrained MGDA: explicit experimental solver

Date: 2026-09-22. This solver addresses the direction/projection mismatch found in
the dynamics audit. It is an opt-in implementation of
box-constrained multiobjective steepest descent, **not a replacement for the
existing `MGDAUBSolver`, and not a demonstrated performance improvement**.

## Supported contract

```python
import torch
from libmoon.problem.synthetic.zdt import ZDT1
from libmoon.solver.gradient.methods import BoxMGDASolver

problem = ZDT1(n_var=10)
x = torch.rand(8, 10, device="cuda", dtype=torch.float64) * 0.9 + 0.05
solver = BoxMGDASolver(problem, n_epoch=200, step_size=1.0)
result = solver.solve(x)
print(result["stop_reason"], result["stationarity_norm"])
```

The first version supports exactly two objectives and independent, deterministic,
differentiable particles with finite box bounds, using float32 or float64. Invalid
objective counts, nonfinite inputs, infeasible initial points, invalid parameters,
uncertified directions and exhausted line searches raise explicitly. Initial points
are never silently projected or mutated. Neural-network shared-parameter batches,
stochastic objectives and general nonlinear constraints are outside this contract.

Direction computation and objective/Jacobian evaluation stay on the input device.
The dual solve uses vectorized Torch bisection, not a CPU QP solver. NumPy conversion
is used for returned histories. CPU/SciPy QP solves are independent test references.

Defaults: initial line-search multiplier 1, 500 maximum accepted updates,
stationarity tolerance 1e-6, Armijo coefficient 1e-4, backtracking factor 0.5,
40 permitted backtracks (41 attempts), and bound margin 1e-5. The margin shrinks
each interval to `[lower+margin, upper-margin]`; set it explicitly for each problem.
In particular, margin 0 does not make ZDT1 differentiable at x0=0. The default
margin matches the legacy synthetic solver's feasible set.

`step_size` is a multiplier of a feasible direction, constrained to (0,1]. It is
not an Adam learning rate. This solver has no momentum, preference weights, or
mechanism for distributing solutions across a Pareto front.

## Direction and acceptance rule

For each particle, with Jacobian J and shrunken bounds l,u, solve

```
minimize_d  0.5 ||d||² + max_i (J_i d)
subject to l-x <= d <= u-x.
```

The direction subproblem includes the box. For a dual weight a in [0,1], define
`q(a) = a J_1 + (1-a) J_2`. Minimization over d gives
`d(a) = clip(-q(a), l-x, u-x)`. The scalar dual is concave, with derivative
`(J_1-J_2) @ d(a)`; monotone bisection finds a maximizer, including endpoints.
Float64 uses 64 iterations and float32 uses 32. The primal-dual gap is computed
and checked before the direction is used. Independent tests instead solve the
primal in `(d,t)` with SciPy/SLSQP, including active bounds and degenerate gradients.

Round 9 adds a numerical correction: if cancellation makes the computed direction's
primal value worse than feasible d=0, use zero while retaining the original dual
lower bound in the certificate. Input validation is also separated from direction
optimization. See [dominance refinement](DOMINANCE_REFINEMENT.md) for the saved
near-endpoint regression, failed initial study and complete corrected rerun.

For a nonzero exact solution, the feasible comparison d=0 and the projection
optimality condition imply `max_i J_i d <= -||d||²`. Thus it is a strict common
descent direction before numerical error. The implementation additionally checks
strict descent for active particles. Every accepted trial must satisfy, for both
objectives,

```
f_i(x + s*d) <= f_i(x) + 1e-4*s*(J_i d)
f_i(x + s*d) <= f_i(x)
```

Each particle backtracks separately; already accepted and stationary particles
stay fixed. Since s<=1, the step remains in the convex box. A final clamp repairs
floating-point roundoff only; tests bound this correction and verify its exact
effect. If no acceptable nonzero move is representable within the attempt budget,
the solver reports a failure rather than claiming stationarity.

This direction-plus-line-search construction belongs to the established family
of multiobjective projected descent methods. See the primary paper
[Zhao et al. (2021), Convergence Analysis of a Projected Gradient Method for
Multiobjective Optimization Problems](https://jnva.biemdas.com/issues/JNVA2021-6-6.pdf)
for that broader setting and its conditional convergence results. The scalar dual
implementation and checks above specify this library's concrete box/two-objective
variant; this addition is not a new algorithmic novelty claim or a claim that every
problem in the library satisfies a convergence theorem's assumptions.

## Weak stationarity is a material limitation

The stopping residual is the norm of the direction subproblem's solution, not
the size of the last accepted step. When all residuals are <=1e-6 the reason is
`stationarity_tolerance`; otherwise reaching the budget reports `max_epochs`.
Final residuals are freshly computed even when the budget is exhausted.

This certifies only an approximate first-order absence of a direction that
strictly decreases **both** objectives. It does not certify a nondominated point.
For example, on ZDT1, x0=1e-5 and all other coordinates 0.5 is stationary for this
criterion: f1 cannot decrease within the box. Yet lowering the other coordinates
improves f2 without changing f1. A regression test preserves this distinction.

On the known front of the shrunken ZDT1 box (tail coordinates all 1e-5), the solver
correctly returns zero updates. The earlier unconstrained MGDA followed by clipping
moves away from these points and increases f2. Both this positive contract test
and the dominated-stationary counterexample are retained.

## Saved results and histories

`x`, `y` are matching final arrays; `x_history`, `y_history` include the initial
state and every accepted state, of length `n_iter+1`. This differs intentionally
from the legacy solver's pre-update-only objective history. `step_sizes`,
`directions`, `directional_derivatives`, `weights`, `dual_gaps` and
`line_search_trials` have one row per accepted batch update. Inactive directions
and step multipliers are zero. Final `stationarity_norm` and `final_dual_gap`
describe the returned points. `settings` records the complete solver parameters.

`objective_batches` counts all objective evaluations, including repeated gradient
evaluations and rejected line-search trials; `point_evaluations` multiplies this
by the batch size. `line_search_trials` counts pending attempts per particle,
whereas a full batched call also evaluates already accepted/inactive rows. It is
therefore not a replacement for the total evaluation counter.

## Paired CUDA development study

`scripts/benchmark_box_mgda.py` reuses the round 6 baseline protocol and verifies
its frozen files first. The same ZDT1(10 variables)/VLMOP2(2 variables), seeds
0/1/2, eight starting points, float64, HV reference (1.1,1.1) and 1001-point
analytic front are used. All optimization ran on RTX 4060 in `.venv-cuda`.

Two initial multipliers were fixed before seeing results: 0.01 as a same-number
control against the old Adam lr, and 1 as the feasible-direction default. Both
allow at most 200 updates and early stopping only by the stated residual. These
are different optimizer conventions, not an equal-compute or paper-method ranking.

```powershell
.venv-cuda/Scripts/python.exe -I scripts/benchmark_box_mgda.py `
  --output build/benchmarks/box-mgda-v1 --device cuda
.venv-cuda/Scripts/python.exe -I scripts/benchmark_box_mgda.py `
  --verify build/benchmarks/box-mgda-v1
```

The output directory must be new. Actual evidence is stored under
`build/benchmarks/box-mgda-v1`: protocol, installed source ZIP, executed runner,
environment/package manifest, complete objective trials (including rejected ones),
accepted states, direction certificates, failures, counts, and final metrics.
All **12 runs completed, 0 failed**. The original 36-run baseline is unchanged.

Mean ± sample standard deviation across three seeds:

| Problem | Implementation | HV ↑ | IGD+ ↓ |
| --- | --- | ---: | ---: |
| ZDT1 | Legacy MGDA + Adam, lr 0.01 | 0.113379 ± 0 | 0.663424 ± 0 |
| ZDT1 | Box MGDA + Armijo, initial 0.01 | 0 ± 0 | 1.703093 ± 0.149648 |
| ZDT1 | Box MGDA + Armijo, initial 1 | 0 ± 0 | 1.720767 ± 0.149700 |
| VLMOP2 | Legacy MGDA + Adam, lr 0.01 | 0.448072 ± 0.005908 | 0.058918 ± 0.018563 |
| VLMOP2 | Box MGDA + Armijo, initial 0.01 | 0.408523 ± 0.034356 | 0.098779 ± 0.052393 |
| VLMOP2 | Box MGDA + Armijo, initial 1 | 0.421900 ± 0.029698 | 0.096151 ± 0.056832 |

The negative result is retained: **neither initial multiplier improves the final
mean metrics over this legacy baseline on either problem**. All accepted per-point
objectives are nonincreasing, and fixed-reference HV is nondecreasing within each
new run; that property does not imply a competitive final front.

On ZDT1 with multiplier 1, 6/4/4 particles reach x0=1e-5 and the stationary
criterion, despite f2 remaining between 1.881814 and 3.675708 for these particles.
All three batches reach the 200-update budget because other particles remain
active, with maximum final residuals about 0.00085–0.00099. Every final point is
outside the reporting reference region, giving HV 0. With multiplier 0.01 no
particle reaches the tolerance; final maximum residuals are 0.194–0.230.

On VLMOP2 with multiplier 1 all particles reach the tolerance in 14/14/15 accepted
updates. That still yields poorer final coverage than the legacy runs. The solver
does not attempt to move between locally stationary tradeoffs to fill front gaps.

Cost accounting matters:

| Problem | Initial multiplier | Accepted batch updates (seeds 0/1/2) | Objective batches (seeds 0/1/2) |
| --- | ---: | --- | --- |
| ZDT1 | 0.01 | 200 / 200 / 200 | 401 / 401 / 401 |
| ZDT1 | 1 | 200 / 200 / 200 | 1435 / 1430 / 1430 |
| VLMOP2 | 0.01 | 200 / 200 / 200 | 401 / 401 / 401 |
| VLMOP2 | 1 | 14 / 14 / 15 | 30 / 30 / 32 |

The legacy runs use 201 objective batches each. All batches contain eight points;
the new counts include the final residual evaluation. Time includes history
recording and is not used to claim a speedup.

## Validation and next decision

The offline verifier checks file hashes, expected runs, paired initial points,
all trial values and bounds, accepted Armijo inequalities, monotone objectives/HV,
direction/weight consistency, independently recomputed Jacobians and dual gaps,
fresh final residuals, metric values and evaluation counts. The first replay found
an overly strict equality comparison between NumPy-reported initial metrics and
CUDA-evaluated initial objectives. The verifier was corrected to replay the
original NumPy reporting path and separately compare CPU/CUDA objectives with
tolerance. No optimization was repeated and no stored results were changed;
the copied executed runner preserves the original verifier, while the current
repository script and validation replay log record the correction.

Independent tests cover primal QP optimality on both devices/dtypes, unconstrained
interior equivalence, front stationarity, dominated stationary points, actual
backtracking, stationary-particle freezing, finite-step Armijo decrease, bounds,
input errors and explicit failure. Installation evidence is under
`build/validation/round8-cuda`; current totals are in CODE_AUDIT.md.

Keep this solver experimental. Round 9 implements and tests an explicit
[dominance-preserving refiner](DOMINANCE_REFINEMENT.md), with its own constrained
subproblem and actual-objective guard. It improves the dominated ZDT1 endpoints
without changing this solver's stopping semantics. Front coverage remains a
separate, unresolved requirement.
