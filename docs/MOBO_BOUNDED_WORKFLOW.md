# Finite-query MOBO workflow

For [Joint Entropy Search](API_REFERENCE.md#joint-entropy-search-jes), use `method="jes"` with the `mobo` extra. BoTorch selects the whole batch using information about Pareto-optimal designs and their objective values.

For [STAGE-BO and MOCOBO](API_REFERENCE.md#stage-bo-and-mocobo), choose `stage_bo` for front coverage or `mocobo` for a small set covering individual objectives. [Paired convergence plots](../results/mobo/README.md#log-hv-difference)

For [MOBO-OSD](API_REFERENCE.md#mobo-osd), select `method="mobo_osd"`. The base dependencies suffice for this method. The commands below cover the inherited DirHV-EGO workflow.

`run_bounded` reuses existing `DirHVEGOSolver`, Gaussian-process and HV components.
It adds a query-counting NumPy vector-oracle adapter, a Sobol control, saved
observations and timing records. This is a CPU float64 engineering workflow.
Install the existing `mobo` extra; validation used BoTorch 0.11.3 with no upgrade
to an active experiment environment.

For the Adult fairness HPO oracle, DirHV-EGO can explicitly enable the
`projected_newton_integrated.v1` GP recovery policy by passing
`gp_recovery_policy='projected_newton_integrated.v1'` to `run_bounded` or
`run_mobo`. The default is unchanged. The option is accepted only for the
three-variable, two-objective Adult oracle in its unit box. Failed native fits
and any successful local recovery remain visible in the checkpoint's `gp_fits`;
an unsuccessful recovery still reports the native optimizer warning. The saved
policy and its implementation are bound into the checkpoint and restored on
resume. Historical runs retain their original configuration and source binding.

For the Matérn 5/2 GP used by DirHV-EGO, the opt-in
[`matern52_projected_gradient.v1` policy](MOBO_GP_RECOVERY.md) additionally
checks projected gradients and continues difficult fits at higher precision.

```sh
python examples/mobo_bounded_workflow.py --method sobol --budget 12 --seed 23 --output results/vlmop-sobol
python examples/mobo_bounded_workflow.py --method dirhvego --budget 12 --seed 23 --output results/vlmop-dirhvego
```

Both use the same six Sobol initial points. Default total budget 12 includes the
initial points; batches have at most two points, including a short final batch.
The development acquisition search uses eight simplex partitions and three
MOEA/D iterations. It is deliberately finite and is not a paper performance
configuration. No runtime deadline or time-triggered termination is set.

## VLMOP2 identity

`vlmop2_d5_m2_physical_pm2.v1` has D=5, M=2, physical bounds [-2,2]^5,
`f_1=1-exp(-sum_j(x_j-1/sqrt(5))^2)` and
`f_2=1-exp(-sum_j(x_j+1/sqrt(5))^2)`. Both are minimized; HV reference is [1,1].
It is deterministic and unconstrained. Bounds are explicit arguments to the
existing VLMOP2; the legacy default [-1,1] is unchanged.

The source definition is
[MOBO-OSD at 11419563](https://github.com/LamNgo1/mobo-osd/blob/114195634070ba3e111f9b25c5edd041c8c78398/_test_functions/synthetic/vlmop.py).
That source accepts unit-cube inputs and maps them to [-2,2]; our oracle logs
physical coordinates. The source's reference table uses 1.0. A separate source
definition check compares 16 points, including bounds and midpoint, before the
finite-query runs. Those reference checks are recorded separately from each
optimizer's query budget. No MOBO-OSD optimization method is implemented here.

## Oracle contract and evidence

`BudgetedOracle` accepts an N x D batch and returns N full M-objective vectors.
Every attempted row spends one query, including repeats and failures. Input
validation occurs before dispatch. Attempt records precede the oracle call;
success or failure follows. Exceptions stop the workflow, with no retry or
silent budget replacement. Exact duplicate *input rows* are counted and allowed.
No noise resampling or duplicate-repair policy is imposed.

`queries.jsonl` stores physical inputs, outputs, call boundaries and elapsed
oracle time. `observations.npz` stores final X/Y, reference and initial unit design.
`result.json` records attempted/successful/failed queries, HV by spent budget,
oracle time, GP fit time, acquisition time, and remaining time. Fit time wraps
the unchanged GP fit call. Remaining time includes normalization, HV and
bookkeeping. Earlier receipts retain their original combined timing fields.
Result checking does not secretly reevaluate the oracle inside the run.
Saved observations can be inspected in a fresh process. The source workflow now
also saves `checkpoint.json` after each complete query batch, including before
the first query. Explicit recovery is described below. Earlier development
wheels and their saved-observation evidence retain their original scope.

## Save and resume at a complete query batch

Pause a new run at eight successful queries, retaining the original total budget:

```sh
python examples/mobo_bounded_workflow.py --method dirhvego --seed 29 --budget 11 --stop-after 8 --output results/mobo-prefix
python examples/mobo_bounded_workflow.py --resume results/mobo-prefix/checkpoint.json --output results/mobo-resumed
```

The second process performs the three remaining queries. `--stop-after` is a
cumulative query count at a complete batch boundary, including zero or the final
short batch. It is a query budget control. Neither command sets a time limit.
`--method`, `--seed` and `--budget` are omitted on recovery because the checkpoint
retains them, together with `--initial` and `--batch`. New runs can set these
query-count parameters explicitly; they cannot extend an old checkpoint budget.
Output directories must be new; the parent checkpoint and journal
remain unchanged. Resuming a completed checkpoint performs zero oracle calls.

The Python API is `resume_bounded(callback, checkpoint, identity=..., bounds=...,
n_obj=..., reference=..., output=...)`. The supplied oracle contract must match
the saved contract. The checkpoint contains physical X/Y observations, the initial
design, Sobol position, NumPy/Python/Torch CPU RNG states, HV history, query budget
and acquisition configuration. It also binds the numerical package versions and
workflow/core source identities. This recovery mode requires the same runtime
and implementation; it does not promise cross-platform bitwise continuation.

DirHVEGO fits fresh Gaussian processes from the complete observation archive at
each new batch, as the existing core already does. There is no persistent fitted
GP or acquisition population crossing a batch boundary. Recovery rebuilds these
derived objects and restores the saved RNG before the next acquisition search.
Sobol recovery continues the saved design sequence. The caller's global RNG
streams are restored after either API returns.

`queries.jsonl` records and fsyncs an attempt before invoking the callback. The
checkpoint binds the exact journal at its last committed boundary. Recovery
checks the journal against the saved X/Y and count without calling the oracle.
An appended attempt, failure, incomplete line or other journal change causes
recovery to stop before any new query. A failure consumes the attempted budget
and is retained; the workflow never refunds or automatically repeats an ambiguous
external evaluation. Recovery from a process loss during an oracle call requires
separate reconciliation of that external call. Callback-side state is not saved;
this interface qualifies deterministic/stateless oracles with a stable declared
identity.

Finite CPU qualification covers both Sobol and DirHVEGO, partial final batches,
pre-query and intermediate checkpoints, unchanged parent artifacts, and rejection
of changed contracts or failed/uncommitted queries. VLMOP2-D5 seed29 uses a total
budget of 11: an uninterrupted run matches a fresh-process 8+3 continuation in
X/Y, RNG, HV and configuration exactly. Timing and parent provenance are reported
separately. The earlier seed23 results are reused as historical evidence.

## Speed Reducer reference case

The local first-round verification also calls the locked external RE35 reference
through the same generic oracle interface. This is D=7, M=3. Bounds are
`[2.6,.7,17,7.3,7.3,2.9,5]` to `[3.6,.8,28,8.3,8.3,3.9,5.5]`.
The third input is rounded by NumPy's ties-to-even rule. Objectives are weight,
stress, and the sum of 11 positive constraint violations. Thus the third
objective is a violation penalty; it is not a third physical performance metric
or a feasibility-filtered constrained optimization run. Reference is
`[6735.9,1761.17,402.34]`, from the locked MOBO-OSD reference table.

Although the MOBO-OSD repository has an MIT top-level license, its bundled
`reproblems/reproblem.py` retains Ryoji Tanabe's GPL-3.0-or-later notice. That
reference remains in the local source archive and is not vendored into the
library package. The private verification driver records the file hash and
calls it without changing its definitions or license. A public packaged RE35
implementation and its distribution terms remain unresolved. No library-wide
license change or publication has been performed.
## Fixed 160-query application panel

The 2026-10-24 increment completed VLMOP2-D5 and the same external RE35 reference
with Sobol and DirHVEGO, design seeds 40--44, initial 32 points, batch 4 and 160
attempted vector queries per run: 20 runs and 3,200 successful queries, zero oracle
failures. All ten paired initial designs and the saved query/HV records were
independently checked without new oracle or GP calls. The existing finite
eight-partition/three-iteration acquisition settings remained unchanged.

The driver initially used a nonexistent `successful` result field after each
run had already completed. The 20 receipt errors and original logs are retained;
the corrected aggregate uses the saved `completed` count. No queries or fits
were repeated. This result is a finite application panel with five design seeds,
not an additional implemented BO family or a reproduction of a paper's tuning.
