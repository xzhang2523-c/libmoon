# Adult multi-objective hyperparameter search

`AdultFairnessHPO` provides an objective callback for the unified MOBO
workflow. It minimizes classification error and the absolute difference in
positive prediction rates between the recorded gender groups. These are
empirical validation metrics; they are not guarantees of fairness in
production.

```python
from libmoon.problem.mtl.adult_mobo import AdultFairnessHPO
from libmoon.solver.mobo.unified_workflow import run_mobo

problem = AdultFairnessHPO('/path/to/adult.csv', split_seed=20261104)
result = run_mobo(problem.evaluate, identity=problem.identity,
                  bounds=problem.bounds, n_obj=2,
                  reference=problem.reference, method='sobol',
                  seed=0, budget=40, batch=4, output='adult-search')
```

A candidate has three values in the unit cube, representing logistic-regression
regularization, positive-class weight and global prediction threshold. Each
candidate fits a CPU model. Preprocessing is fitted on the training split, and
gender is excluded from model features; the fixed validation split supplies
both objectives. The search callback never evaluates the held-out split. The fixed reference point is `[1.01, 1.01]` because both
objectives lie in `[0, 1]`.

The unified workflow can import previously observed initial points, charge
them to each method's budget without fitting them again, and record later
queries. A checkpoint bridge may preserve a completed query prefix across an
explicit runtime transition; it does not promise that later optimization will
follow an identical numerical trajectory.

## Fixed-candidate evaluation

The recorded panel used 160 queries per path. All 18 searches (six methods
and three seeds) had a separate final held-out evaluation after candidate
selection was frozen. Match the [validation](../results/mtl/README.md#validation)
and [held-out](../results/mtl/README.md#heldout) entries by method and seed.
These are two views of the same 18 paths. The short example above uses a
smaller demonstration budget and has no held-out step.
