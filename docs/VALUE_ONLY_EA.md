# Budgeted value-only evolutionary optimization

Use any of [13 evolutionary algorithms](MOEA_CATALOG.md) or Sobol sampling
with the same evaluation budget. Set `backend="libmoon"` for independent native
search or keep `backend="pymoo"` for the [pymoo](https://pymoo.org/) implementation.
LibMOON handles bounds, counts and recovery. When using pymoo, cite [Blank & Deb (2020)](https://doi.org/10.1109/ACCESS.2020.2990567)
and the [algorithm paper](MOEA_CATALOG.md#choosing-a-method).

Install this repository revision in a separate environment, or install a wheel
built from it. The new workflow is available in the repository; a new package
release has not been published.

```sh
python -m pip install 'packages/libmoon-0.2.2-py3-none-any.whl[value-only-ea]'
```

From a checkout containing these changes:

```sh
python -m pip install '.[value-only-ea]'
```

The pymoo backend requires pymoo 0.6.2 or later in the 0.6 series. Existing library
workflows retain their previous dependency range. New methods reject an older
backend with an installation message rather than silently selecting another
algorithm. The validated profile uses pymoo 0.6.2, NumPy 1.26.4 and SciPy 1.14.1.

## MOEA on a LibMOON problem

The [zero-order module](ZEROTH_ORDER_WORKFLOW.md) exports the same `solve_moea` function and `MOEA_METHODS` tuple as `libmoon.solver.moea`. Both imports use the same implementation.

The in-memory interface accepts a deterministic, box-bounded minimization problem.
Use any method ID in `MOEA_METHODS` or a paper label such as `NSGA-III`.
See the [method catalog](MOEA_CATALOG.md) for R-NSGA-II/III aspiration points,
C-TAEA inequality constraints and population requirements.

```python
from libmoon.solver.zeroth_order import MOEA_METHODS, solve_moea
from libmoon.util import get_problem

problem = get_problem("VLMOP2", n_var=10)
for method in MOEA_METHODS:
    result = solve_moea(problem, method, backend="libmoon", seed=0, population_size=45,
                        budget=1800, reference=[1., 1.])
    print(method, result["point_evaluations"], result["hypervolume"])
```

`x` and `y` contain the unique nondominated observations in physical units.
`evaluated_x` and `evaluated_y` keep every evaluation in order, including
a partial last batch. The optional `initial_design` is in the unit cube.
The reporting reference defaults to LibMOON's per-problem HV reference.
Set it explicitly to compare with a specific benchmark.

For a three-objective DTLZ2 example, use `get_problem("DTLZ2", n_obj=3)`
with `population_size=45` and `reference=[1.2, 1.2, 1.2]`.
The [five-seed comparison](../results/moea/README.md) covers MOEA/D, NSGA-II and SMS-EMOA only.
Use the callback interface below for a query journal and recovery.

## A callback that supplies values only

```python
import numpy as np
from libmoon.solver.value_only_ea import run_value_only, resume_value_only, observed_front

def evaluate(x):
    return np.column_stack((np.sum(x*x, axis=1), np.sum((x-.7)**2, axis=1)))

result = run_value_only(
    evaluate, identity="my-two-objective-design.v1",
    bounds=[[0., 0., 0., 0.], [1., 1., 1., 1.]],
    n_obj=2, reference=[5., 5.], method="nsga2", seed=0,
    budget=300, population_size=15,
    output="results/design-prefix", stop_after=30,
)
result = resume_value_only(
    evaluate, "results/design-prefix/checkpoint.json",
    identity="my-two-objective-design.v1", output="results/design-final",
)
front = observed_front("results/design-final/checkpoint.json")
```

The callback receives a finite NumPy float64 `N x D` batch in physical units
and returns finite raw minimization values with shape `N x M`. It needs no
gradient interface. The current workflow supports deterministic, bound-only
problems. Model explicit nonlinear constraints in a separate application
contract; the workflow does not invent a penalty or a constraint treatment.

Every initial, duplicate and failed vector attempt consumes the same budget.
Initialization is not free. A request to evaluate beyond the remaining budget
is prevented. The workflow can save part of a proposed offspring batch, so an
arbitrary query cap does not require completing a generation or exceeding the
cap. Backend evaluation counts can temporarily lag real queries for a partially
evaluated batch; `completed` and the query journal report real callback rows.

All methods use the same-seed scrambled Sobol initial population unless an
explicit unit-cube design is supplied. The following settings describe the default pymoo backend.
For the native implementation see [backend differences](MOEA_CATALOG.md#comparing-the-backends).
NSGA-II uses pymoo's
rank/crowding selection, SBX probability .9/eta15 and PM eta20. MOEA/D uses a
Das-Dennis reference lattice, Tchebycheff decomposition, up to ten neighbors,
neighbor mating probability .9, SBX probability1/eta20 and PM eta20. Its population
must match the lattice size; fifteen points use fourteen partitions for two
objectives or four partitions for three objectives.

SMS-EMOA uses one offspring per update. The last nondominated rank loses its
least hypervolume contributor. The backend normalizes objectives against the
parent population for survival. The fixed reporting reference does not steer
the selection step. Operators otherwise retain
the backend defaults. These are explicit workflow configurations, not claims
of an exact original-paper experiment reproduction.

## Objective units and set metrics

`REValueProblem(source, 'RE35')` accepts a caller-supplied RE35 definition with
seven variables and three objectives. It retains the third decision variable's
rounding and the author's third objective, the sum of eleven original constraint
violations. The adapter does not introduce a penalty, relax rounding, or expose
those eleven quantities as new constraints. It records `rounded_variables=(2,)`
and the folded-objective contract; other supported cases remain bound-only.
Use fixed author objective scales and a reference in the same raw units when
comparing this route with the existing RE21/RE37 value-only panel.

Decision vectors are normalized internally to the unit cube. Optional
`objective_offset` and positive `objective_scale` specify a fixed affine
transform for backend selection and reported hypervolume. Keep these inputs
fixed before running. The journal and checkpoint preserve raw physical
coordinates and raw objective values. `reference` is supplied in raw units.

`observed_front` computes the nondominated archive of all successful queried
points and its hypervolume, using no extra objective evaluations. This archive
can differ from the final selected population. It does not establish that
the true Pareto front or its complete coverage is known. The callback identity,
dimensions, reference, objective transform, initialization and method settings
are fixed in the saved contract.

## Saving and resuming

Each successful proposal boundary writes `checkpoint.json`, `queries.jsonl`
and `result.json`. A partial offspring batch is also a valid saved boundary.
Recovery rebuilds the backend ask/tell state using the original seed and saved
objective vectors. It compares every regenerated proposal and the saved
population/random-stream witness before continuing. No objective callback is
called during reconstruction. This also handles MOEA/D's active Python
generator without relying on pickled executable objects.

Reconstruction has a cost proportional to the saved proposal history; its
time is recorded separately. The saved NumPy and SciPy versions must match. The pymoo backend also checks the pymoo version. The checkpoint selects the backend on resume.
Checkpoint loading does not change the budget, method or caller's random
streams. If the durable query journal contains attempts after the last
committed checkpoint, loading refuses to repeat them. Preserve those records
and inspect the interruption rather than retrying failed or uncertain queries.
The current validation covers recovery on the same CPU runtime; it does not
establish equivalent continuation across operating systems or hardware.

## Separately supplied RE engineering cases

`REValueProblem` adapts a user-supplied RE-suite Python source for RE21 and RE37.
The package does not download or redistribute that source. Use the chosen
implementation and its corresponding ideal/nadir data consistently. The
author's repository contains corrected and historical `bug_*` data; do not
mix them. These are analytic engineering benchmarks, not physical experiments.

```sh
python -m libmoon.solver.value_only_cli \
  --re-source /path/to/reproblem.py --problem RE37 \
  --method moead --seed 0 --query-budget 300 \
  --ideal-file /path/to/ideal_point_RE37.dat \
  --nadir-file /path/to/nadir_point_RE37.dat \
  --stop-after 30 --output ./results/re37-prefix

python -m libmoon.solver.value_only_cli \
  --re-source /path/to/reproblem.py --problem RE37 \
  --resume ./results/re37-prefix/checkpoint.json \
  --output ./results/re37-final
```

The entry uses `(raw_y-ideal)/(nadir-ideal)` for backend objectives and a
normalized reference of1.1 in each coordinate. The ideal/nadir files are
externally supplied benchmark estimates, not bounds inferred from the current
results or guaranteed global ideal/nadir points. RE37 has three optimized
responses in the selected source; do not label its third coordinate as the
RE35 constraint-penalty objective. The source identity is checked on resume.

For source-checkout use, `examples/value_only_engineering.py` calls the same
installed entry. Each output includes raw queries, a saved contract, set
metrics and actual query/cost counts. There is no wall-clock termination or
automatic retry.

References: [pymoo NSGA-II](https://pymoo.org/algorithms/moo/nsga2.html),
[pymoo MOEA/D](https://pymoo.org/algorithms/moo/moead.html),
[pymoo SMS-EMOA](https://pymoo.org/algorithms/moo/sms.html),
[pymoo ask/tell interface](https://pymoo.org/algorithms/usage.html), and the
[RE-suite author repository](https://github.com/ryojitanabe/reproblems).
