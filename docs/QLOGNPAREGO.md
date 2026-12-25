# qLogNParEGO in the common MOBO workflow

`run_mobo(method="qlognparego", ...)` integrates BoTorch's published
qLogNParEGO acquisition with LibMOON's minimization, initial-observation,
query-budget and batch-checkpoint interfaces. It is an external algorithm
integration. BoTorch 0.11.3 is the checked backend; versions missing the
`qLogNParEGO` class raise an explanatory import error.

Install the current source with `python -m pip install ".[mobo-modern]"`, or
install the locally built wheel with its `mobo-modern` extra. The
[installed-method guide](INSTALLED_METHOD_WORKFLOWS.md) shows a clean CPU setup
and repository-independent examples. The older `mobo` extra retains its older
backend range for inherited workflows.

The adapter fits a `SingleTaskGP` to unit-coordinate inputs and negated
objective observations, using standardized outcomes and float64 arithmetic.
For each member of a proposed batch it samples a new positive simplex weight,
optimizes a one-point acquisition and passes already selected batch members
as `X_pending`. The full candidate batch is then evaluated by the objective
callback. This is sequential random scalarization, not joint qLogEHVI.

The acquisition uses upstream qLogNEI posterior semantics with a learned-noise
GP. It can be used on deterministic observations, but that does not establish
support or scientific results for an externally noisy problem. The supplied
minimization-space reference point is used for reported hypervolume; ParEGO's
scalarization does not use an HV reference point.

## Run and recover

This small analytic example demonstrates the API and query counts. Its budget
is a software example, not an experimental recommendation.

```python
import numpy as np
import torch
from libmoon.solver.mobo.unified_workflow import run_mobo, resume_mobo

torch.set_num_threads(1)

def objective(x):
    return np.column_stack(((x**2).sum(axis=1), ((x - 1)**2).sum(axis=1)))

contract = dict(identity="quadratic-demo", bounds=[[0., 0.], [1., 1.]],
                n_obj=2, reference=[3., 3.])
design = np.array([[.1, .2], [.3, .7], [.6, .4], [.9, .8]])
run_mobo(objective, **contract, method="qlognparego", seed=0, budget=8,
         batch=2, initial_design=design, output="parego-prefix", stop_after=6,
         solver_options={"device": "cpu"})
resume_mobo(objective, "parego-prefix/checkpoint.json", **contract,
            output="parego-final")
```

Each output directory must be new. `budget` counts vector-valued objective
attempts, including initial, duplicate and failed attempts. Optional
`initial_observations` and `initial_source` import an explicitly identified
saved bank without invoking the callback; those rows still consume each
method's own budget. Resume neither re-evaluates committed observations nor
changes the original budget. An unresolved or failed query prevents silent
replay from the preceding checkpoint.

The checkpoint retains observations, query journal, configuration, CPU random
streams and, for CUDA, the selected device's random stream. It records every
candidate's realized scalarization weight, MC seed, pending count, acquisition
value and numerical warnings. At a new batch the GP is fitted again from the
saved observations. This is recovery at a completed query batch, not recovery
inside a partially executed oracle call or SciPy optimization.

## Numerical settings and devices

`solver_options` accepts positive integer `mc_samples`, `num_restarts`,
`raw_samples`, and `maxiter`, defaulting to 128, 10, 512 and 200. These are
Monte Carlo and numerical optimization settings; there is no wall-clock
termination setting. Baseline pruning is disabled and the upstream posterior
root cache is enabled. Acquisition optimizer warnings are retained without
automatically repeating the acquisition optimization.

`device` is `"cpu"` by default, or an explicit CUDA device such as `"cuda:0"`.
The GP and acquisition use that device while the objective callback receives
physical-coordinate NumPy arrays. CPU and CUDA have different saved execution
identities; the loader does not silently migrate a CPU run to CUDA. Timing
includes input transfer and CUDA synchronization around fitting/acquisition,
but excludes Python process startup and package imports. Compare measured
costs before choosing a device; a small GP is not necessarily faster on a GPU.

For deterministic CUDA execution, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before
starting Python and configure PyTorch's deterministic arithmetic as required
by the experiment. The workflow preserves the caller's CPU and selected CUDA
random streams. CPU/GPU runs must compare their recorded weights and MC seeds
before claiming that their stochastic inputs were paired.

Tests cover the upstream acquisition values and gradients, sequential pending
points, genuine callback execution, exact CPU batch recovery, preserved
initial observations, and rejection of replay after a failed query. A method
comparison must additionally report its problem, seed set, actual queries,
evaluation reference, numerical warnings and measured costs.

Method source: [BoTorch 0.11.3 qLogNParEGO](https://github.com/meta-pytorch/botorch/blob/v0.11.3/botorch/acquisition/multi_objective/parego.py).
