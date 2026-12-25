# Experimental dominance refinement of saved solution sets

Date: 2026-09-22. The opt-in `DominanceRefiner` addresses the dominated weak
stationary points found in [the BoxMGDA study](BOX_MGDA.md). It does not replace
MGDA/BoxMGDA or supply a front-coverage mechanism. Its accepted updates improve
at least one **evaluated** objective without increasing either evaluated objective.

## Usage and scope

```python
import torch
from libmoon.problem.synthetic.zdt import ZDT1
from libmoon.solver.gradient.methods import DominanceRefiner

problem = ZDT1(n_var=4)
x = torch.tensor([[1e-5, 0.5, 0.5, 0.5]], device="cuda", dtype=torch.float64)
result = DominanceRefiner(problem).solve(x)
print(result["y"], result["particle_status"])
```

To refine another solver's results, pass its final decision matrix as a Tensor on
the desired device. Input decisions are copied, never mutated. Supported problems
have exactly two differentiable, deterministic objectives, independent particles,
finite box bounds, and float32/float64 inputs. Direction computation and objective
evaluation stay on the input device. General nonlinear constraints, shared-parameter
particles and stochastic objectives are outside this contract.

Defaults are 50 refinement iterations, initial step multiplier 1, direction norm
tolerance 1e-6, relative improvement floor 1e-12, Armijo coefficient 1e-4,
backtracking factor 0.5, 30 backtracks per target, and bound margin 1e-5.
The margin explicitly defines the feasible box; the default matches prior runs.

## Linearized subproblem and finite-step guard

For each target objective i and the other objective j, solve the strictly convex QP

```
minimize_d   0.5 ||d||² + grad(f_i) @ d
subject to   grad(f_j) @ d <= 0
             lower + margin - x <= d <= upper - margin - x.
```

The scalar multiplier lambda>=0 gives
`d(lambda)=clip(-grad(f_i)-lambda*grad(f_j), lower+margin-x, upper-margin-x)`.
If lambda=0 is feasible, use it. Otherwise bracket a feasible multiplier by
doubling, then bisect the monotone constraint slope. The selected endpoint is
feasible for the linear constraint. Primal-dual gap is `-lambda*(grad(f_j)@d)`;
finite values, linear feasibility and the gap are checked. Both target QPs are
solved, with larger predicted target decrease tried first. If that target cannot
produce an accepted trial, the other is tried. The ordering uses raw objective
units and is not invariant to arbitrary objective rescaling.

The linear constraint alone is insufficient for nonlinear objectives. Every
accepted trial must satisfy all of the following in the actual evaluation dtype:

- Both objective values are finite and nonincreasing, with no additive worsening
  allowance.
- The target satisfies its Armijo decrease bound.
- The target decreases by more than `1e-12 * max(1, abs(old_target))`.

Already accepted/inactive particles stay fixed while other rows backtrack. The
step multiplier is <=1, preserving box feasibility up to a rounding clamp. An
exhausted search leaves the particle unchanged; it is not silently accepted or
relabeled as optimal. Finite precision and the improvement floor bound what can
be detected; these checks are not exact-real-arithmetic or global certificates.

For the known ZDT1 counterexample, x0 remains at 1e-5 while the tail coordinates
decrease to their lower bounds, reducing f2 without worsening f1. A separate
curved example, `f1=x², f2=(x-1)²` at x=0, has a linearized improvement direction
that worsens actual f1 for every nonzero step. The implementation rejects it and
reports blockage. Both examples have CPU/CUDA regression tests.

## Histories and stopping meanings

`x_history`/`y_history` include the initial state and each batch state with at least
one accepted update. `directions`, `slopes`, `targets`, `step_sizes`, `multipliers`,
`dual_gaps` and `trial_counts` describe those updates. Target -1 means that row was
unchanged. `terminal_trial_counts` preserves final unsuccessful attempts separately.
`objective_batches` includes rejected trials and final derivative evaluation;
`point_evaluations` counts all rows of every batched call, including inactive rows.

Per-particle status is one of:

- `linear_direction_tolerance`: neither target QP supplies a sufficiently large
  descent direction. This is a numerical first-order result, not global optimality.
- `line_search_blocked`: a linearized candidate exists, but no attempted finite
  step passes the actual-objective and improvement tests. Curvature, numerical
  resolution or the finite search budget may explain this; it is not convergence.
- `max_epochs`: the refinement budget was consumed while updates were accepted.

The batch stops with `no_accepted_improvement` or `max_epochs`. Fresh final
direction norms and dual gaps accompany the result. A failure in input validation
or QP certification still raises explicitly, distinct from a rejected line search.

## Paired CUDA postprocessing study

The study reuses all frozen endpoints from legacy MGDA and BoxMGDA(initial step 1)
on ZDT1 and VLMOP2, seeds 0/1/2. Each parent had the same original initialization
from the round 6 protocol. No parent optimization is rerun or replaced. Up to 50
new refinement updates are added, with costs reported separately. This is an
endpoint before/after study, not an equal-budget method ranking.

```powershell
.venv-cuda/Scripts/python.exe -I scripts/benchmark_dominance_refinement.py `
  --output build/benchmarks/dominance-refinement-v2 --device cuda
.venv-cuda/Scripts/python.exe -I scripts/benchmark_dominance_refinement.py `
  --verify build/benchmarks/dominance-refinement-v2
```

Use a new output directory for a new run. The actual final evidence is
`build/benchmarks/dominance-refinement-v2`: frozen parent links/hashes, protocol,
installed code snapshot, executed runner, environment, every objective trial,
accepted-state certificates, failure records, costs and metrics. All optimization
used the RTX 4060, CUDA Torch 2.6.0 and float64. HV uses (1.1,1.1); IGD+ uses the
same 1001-point analytic front and independent metric checks as previous rounds.

Mean metrics across three seeds (full precision in `results.json`):

| Problem | Parent | HV before → after | IGD+ before → after | Improved particles by seed |
| --- | --- | ---: | ---: | --- |
| ZDT1 | Legacy MGDA | 0.113379 → 0.113379 | 0.663424 → 0.663424 | 6 / 6 / 7 |
| ZDT1 | BoxMGDA, step 1 | 0 → 0.114854 | 1.720767 → 0.662085 | 8 / 8 / 8 |
| VLMOP2 | Legacy MGDA | 0.448072 → 0.448072 | 0.058918 → 0.058918 | 2 / 2 / 1 |
| VLMOP2 | BoxMGDA, step 1 | 0.421900 → 0.421900 | 0.096151 → 0.096151 | 0 / 0 / 0 |

ZDT1/BoxMGDA after-refinement sample SD is 0.00009050 for HV and 0.00008219 for
IGD+. All 24 particles improve in one accepted batch update per seed. Their first
coordinates still lie between 1e-5 and 2.114e-5: the bad tail coordinates are fixed,
but the front remains concentrated near one endpoint. Legacy MGDA's 19 previously
dominated points improve, but its already-best endpoint determines HV/IGD+, so
those metrics remain exactly unchanged.

VLMOP2/legacy shows only tiny numerical-scale changes (mean HV about +6.6e-13),
despite some target reductions clearing the specified threshold. This is not a
meaningful performance gain. BoxMGDA points do not move; CPU versus CUDA initial
reporting can differ by roughly 1e-16. Final blocked statuses are preserved, rather
than presented as Pareto-optimality certificates.

| Problem / parent | Accepted refinement batches | Additional objective batches | Parent + refinement batches |
| --- | --- | --- | --- |
| ZDT1 / legacy | 1 / 1 / 1 | 4 / 4 / 4 | 205 / 205 / 205 |
| ZDT1 / BoxMGDA | 1 / 1 / 1 | 4 / 4 / 4 | 1439 / 1434 / 1434 |
| VLMOP2 / legacy | 1 / 1 / 7 | 127 / 127 / 505 | 328 / 328 / 706 |
| VLMOP2 / BoxMGDA | 0 / 0 / 0 | 64 / 64 / 64 | 94 / 94 / 96 |

Every objective batch has eight rows. Near curved fronts, rejected trials dominate
the cost. These results support selective use for dominated endpoints, not a
recommendation to attach the refiner to every optimization run. They also show why
improving individual particles need not improve set-based coverage metrics.

## Failure retained and numerical correction

The first attempt, `dominance-refinement-v1`, completed nine runs and failed three
ZDT1/BoxMGDA runs after an initial improvement. Its complete records and source
snapshot remain available. The refiner had reused the full BoxMGDA direction
routine merely to validate inputs; cancellation in that unrelated QP's certificate
then rejected near-endpoint front points. Validation is now a shared input-only
helper, and the refiner certifies only its own halfspace QPs.

The BoxMGDA cancellation case was also corrected independently. When its computed
tiny direction has a worse primal objective than the feasible zero direction, it
selects zero and retains the original dual lower bound to calculate the gap. No
certificate tolerance is relaxed. A saved near-endpoint counterexample now passes
on CPU/CUDA. The same 12-run postprocessing protocol was then rerun in full as v2;
**12 completed, 0 failed**, and offline replay passed. The old failed run is not
included in the final version's means and has not been erased or relabeled.

The final installed wheel passes **233 tests, 0 skips**, including 35 explicit
CUDA cases. `pip check`, CUDA backward probe and synthetic workflow pass; 36
existing GP warnings remain. Evidence is under `build/validation/round9-final-cuda`.
Tests include independent primal SLSQP comparisons for both dtypes/devices,
ZDT1 weak/front points, curvature rejection, actual Armijo/dominance, improvement
floor, numerical cancellation and input failures. Offline study replay recomputes
objective values, accepted slopes, QP projection/gaps, acceptance rules, metrics,
parent bindings and costs. No independent CPU installation matrix or remote CI
execution was added this round.

The remaining scientific problem is front coverage. A monotone refiner cannot
spread a collapsed endpoint set along a tradeoff front because that requires some
objectives to increase. Coverage needs an explicitly separate preference/diversity
mechanism and its own comparison; it should not be smuggled into a dominance guard.
