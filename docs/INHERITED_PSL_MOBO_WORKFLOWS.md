# Conditional PSL and inherited MOBO user workflows

These workflows make the inherited components usable with complete saved state.
They are explicitly seeded source bridges. Historical paper run identities,
driver/wrapper budget differences and reference-point differences remain in the
method provenance; these examples do not establish a full paper reproduction.
The separate [PSL-HV1 and qLogEHVI interfaces](PSL_HV1_QLOGEHVI.md) integrate
external methods. Fixed-input forwards and saved-observation GP/acquisition
checks are distinct from trained-model or post-query recovery evidence.

## One conditional Pareto-set model

```bash
python examples/conditional_psl_workflow.py --output psl-prefix --updates 1500
python examples/conditional_psl_workflow.py --output psl-final --updates 1500 --checkpoint psl-prefix/checkpoint.pt
```

For a longer run, `--checkpoint-every 100` saves an initial boundary and then
every 100 completed updates. This is an update count, not a time limit. On a
step failure, `failure.json` records the phase and available core inputs; the
last completed checkpoint is retained. Resume explicitly in a new output
directory using `--checkpoint`, the same `--rule` and the same `--seed`.
EPO/PMGDA checkpoints also check the numerical backend, relevant source and
PMGDA core configuration on load. The `identity` supplied by a caller must
still identify the actual problem implementation; it is not inferred from an
arbitrary Python callback.

```bash
python examples/conditional_psl_workflow.py --rule epo --seed 0 --updates 10 --checkpoint-every 5 --output epo-prefix
python examples/conditional_psl_workflow.py --rule epo --seed 0 --updates 10 --checkpoint-every 5 --checkpoint epo-prefix/checkpoint.pt --output epo-final
```

The second command adds 10 updates. Substitute `--rule pmgda` consistently to
use PMGDA. These are small interface examples, not a scientific comparison.

The CPU workflow uses VLMOP2 D10 on [-1,1]^10, the inherited 2→256→256→256→256→10
network, Adam .001, 128 Dirichlet preferences per update and gradient norm clip1.
`--rule ls` and `--rule tche` select the inherited aggregation rules;
`--rule epo` and `--rule pmgda` use the corresponding decision-space preference
cores. EPO treats the supplied preference as a target ray and uses reciprocal
importance weights; PMGDA uses its own PBI constraint. EPO requires strictly
positive objectives and preferences. PMGDA coefficients need not be simplex
weights. Core failures are surfaced; restore a complete checkpoint before
continuing after a failed step. One model
predicts all20 fixed preferences from .01 to .99. Checkpoints preserve its weights,
Adam moments, completed steps, loss history and local Dirichlet sampler state.
The workflow preserves the caller's global random streams. This model has no
dropout or random operations after its seeded initialization.

For direct consumption, construct `ConditionalPSLWorkflow` with the saved
problem, identity and configuration, call `load`, then `predict(preferences)`.
The example's `--updates 0 --checkpoint ...` exports predictions without training.
`generate(preferences)` returns decisions without evaluating the objectives;
`predict(preferences)` additionally evaluates one objective vector per row.
Each LS/Tche step evaluates one vector per sampled preference. EPO/PMGDA also
evaluate a detached decision batch to construct the decision-space Jacobian,
so each such step evaluates two vectors per sampled preference. Their model loss
uses the inherited mean over both preferences and objective coordinates.

## Source-budget PSL-DirHV-EI

Install the optional `mobo` dependencies before using this workflow.

```bash
python examples/mobo_upstream_workflow.py --output mobo-prefix --stop-after 92
python examples/mobo_upstream_workflow.py --output mobo-final --checkpoint mobo-prefix/checkpoint.json
```

ZDT1 D8 uses one saved LHS87 bank, batch5 and a total of200 real vector queries.
The last batch contains3 rows. Every attempted vector query spends the budget,
including repeats and failures. A failed or unresolved attempt is retained and
blocks silent recovery. GP and PSL models are refit per batch, following the
inherited implementation, with1000 PSL updates,10 update preferences and1000
candidates. Numerical guards in the current inherited cores remain active.

Recovery in a new directory preserves observations, the original design,
query journal and Python/NumPy/Torch RNG states. It refits derived GP/PSL state
before the next acquisition; it does not query previously committed points.
Recovery requires the recorded implementation and numerical stack. The final
report calculates HV with both historical source [1,1] and paper [1.2,1.2]
references on the same saved objective vectors, keeping their identities clear.

The source-budget example is separate from `mobo_bounded_workflow.py` and its
finite Sobol/DirHV development panels. One seed of one inherited method closes
a user workflow; the other two inherited methods and a multi-seed source-budget
comparison require their own evidence.

## Shared initial design and query budget

`run_mobo` gives Sobol, DirHV-EGO, PSL-DirHV-EI and PSL-MOBO the same explicit
initial design and total vector-query budget. The initial design is a finite
N×D array in unit-cube coordinates; it is mapped to the supplied physical
bounds. Initial points, repeats and failed attempted rows all count toward the
budget. Runs remain independent and use separate output directories.

The external BoTorch integrations also use this entry: `qlogehvi` for joint
hypervolume improvement and [`qlognparego`](QLOGNPAREGO.md) for sequential
random scalarization. Their surrogate and acquisition settings retain their
own identities; a common budget does not make their complete pipelines a
single-factor acquisition comparison.

```python
import numpy as np
from libmoon.solver.mobo.unified_workflow import run_mobo, resume_mobo

def objective(x):
    return np.column_stack(((x**2).sum(axis=1), ((x-1)**2).sum(axis=1)))

design = np.array([[.1, .2], [.3, .7], [.6, .4], [.9, .8]])
contract = dict(identity='quadratic-example', bounds=[[0., 0.], [1., 1.]],
                n_obj=2, reference=[3., 3.])
run_mobo(objective, **contract, method='sobol', seed=5, budget=8, batch=2,
         initial_design=design, output='prefix', stop_after=6)
resume_mobo(objective, 'prefix/checkpoint.json', **contract, output='final')
```

Reuse the same design and contract when starting another method. By default,
initial rows are evaluated and charged separately for each run. To explicitly
reuse saved observations instead, pass `initial_observations` (N×M values
corresponding row by row to the design) and a nonempty `initial_source`:

```python
saved_y = np.load('saved-initial-observations.npy')
run_mobo(objective, **contract, method='pslmobo', seed=5, budget=8, batch=2,
         initial_design=design, initial_observations=saved_y,
         initial_source='previous-result:initial-observations', output='reused')
```

Imported rows still consume N slots in every method's original total budget,
but do not call the objective again. The result separates `charged`,
`reused_initial` and `new_attempted` (actual callback attempts in that run).
The journal records the imported source; the caller must establish that the
values and design belong to the declared problem and protocol. Resume preserves
these counters and does not re-query either committed or imported rows.
When an external design is supplied, subsequent Sobol sampling starts at the
beginning of its own seeded stream. PSL-MOBO and PSL-DirHV-EI use their recorded
source defaults unless `solver_options` is explicitly provided; reduced options
are development configurations, not source-budget comparisons. The inherited
PSL bridge currently supports two objectives. Results include the requested
primary HV reference, while the historical two-reference H4 output is retained.
The common result reports `timing` for elapsed, oracle, surrogate fitting,
PSL training and acquisition time. A component unused by a method is zero.
Elapsed time covers execution after workflow setup; full process startup may
take longer. Saved observations are chronological, so an HV curve at the
recorded query-batch boundaries can be computed without new oracle calls.

MOBO checkpoints bind their numerical runtime and implementation. Historical
H4 checkpoints remain associated with the implementation used to execute
them; changing the shared workflow does not rewrite or automatically migrate
those checkpoints.
