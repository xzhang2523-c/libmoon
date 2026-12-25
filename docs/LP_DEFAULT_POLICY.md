# EPO and PMGDA LP defaults

EPO and PMGDA now enable positive objective and constraint-row scaling by
default (`lp_scaling=True`) at public solver, core and low-level entry points.
The common default is defined in `core/lp_validation.py`. Explicit
`lp_scaling=False` retains the historical unscaled implementation.

On 2026-10-05, normalization was updated to retain an entire row/RHS or objective
at scale one if division would erase a represented nonzero value. Other rows
still normalize normally, and the original relative feasibility tolerance is
unchanged. PMGDA's tangent QP also gained a strictly feasible primal/dual start.
See the completed numerical repair checks.
The full-budget comparison below predates these two repairs.

## Why change the default?

Scaling preserves the mathematical feasible set and optimizer set. It reduces
numerical sensitivity in GLPK: six saved CPU/CUDA reconstructions pass the
original-constraint certificate, and seven full-budget repair/control runs
completed. Independent HiGHS solutions and random feasible LPs provide checks
beyond merely accepting GLPK's status. Neither backend success nor numerical
scaling guarantees improved optimization quality. Multiple optimal directions
and floating-point differences can change a training trajectory.

The backend, optimization budget, stopping rule and original-constraint
validation are unchanged. Uncertified solutions still raise errors. There is
no substitute solver or approximate-weight fallback. EPO's optional
`lp_time_limit_ms` remains `None`; no universal runtime cutoff has been justified
for arbitrary problem sizes. Scaling does not promise a hard completion deadline.

On 2026-10-13, EPO began passing explicit GLPK boundary and dual tolerances of
`1e-9`. The default backend tolerances returned slightly infeasible weights on
three saved, nearly rank-deficient dominance problems; the apparent objectives
lay beyond independently certified feasible optima. Tighter native accuracy
solves the identical LP. The original-constraint certificate tolerance is not
relaxed, and no alternate algorithm or weights are substituted. PMGDA's
correction LP already uses these native accuracy settings. Historical results
retain their original source and backend configuration.
EPO selects dual simplex (`GLP_DUAL`); tight primal simplex incorrectly refused
41 saved states. This is a native numerical solve policy on the identical LP.

## Evaluation transition

The published 180-development/480-evaluation snapshot used the old LP path.
The seven-run repair study is supporting evidence, not a replacement of only
three failed rows. Its earlier default-off recommendation is superseded by this
software reliability decision; its measurements remain unchanged.

A new-version comparison must re-evaluate the whole affected slice:

- EPO and PMGDA across all eight DTLZ1–4, three/five-objective tasks.
- Repeat development selection with the same candidate rates, seeds and rule;
  do not choose parameters on evaluation seeds.
- Run all ten evaluation seeds per task and method: 160 evaluation runs.
- Preserve every failure and interruption, all original records and versioned
  configuration; never choose between old/new runs by their achieved score.
- Reuse other methods only after verifying that their code, settings and metrics
  are unaffected, and identify their provenance in the assembled comparison.

The existing historical `many_objective_worker.execute` retains an explicit
`lp_scaling=False` default for old protocol replay. It does not inherit the new
library default. A new-version runner must pass and record `lp_scaling=True`
for both affected methods in both development and evaluation, using a new run
root and source snapshot. This avoids silently changing a resumed historical run.

The complete affected slice subsequently finished on 2026-10-05: 72 development
runs (69 successes, three algorithm failures), followed by 160 evaluation runs
(156 successes, four PMGDA algorithm failures). Selection, identities, successful
trajectories, metrics and budgets passed the independent audit. The assembled
480-position comparison includes the 320 approved unchanged-method results;
see the completed comparison.
These measurements preserve the original default-change and historical-run evidence.

## Local validation

The targeted solver checks passed 121 tests. The full CUDA-environment suite
passed 1366 tests and exposed two obsolete test assumptions about the internal
CVXPY problem object. After correcting those tests, both complete affected test
files passed (12 and 20 tests). Product code did not change after the full run;
these overlapping counts must not be summed as a fresh full-suite result.
CI-scoped lint and whitespace checks passed. See the
validation receipt.

Subsequent full regression: **1369 passed, zero failures or skips**, 214.47 seconds.
The new bounded/resumable runner additionally passed eight tests. See
runner usage and recovery.
