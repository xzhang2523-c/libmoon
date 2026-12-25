# PSL-HV1 and qLogEHVI interfaces

These interfaces integrate existing published methods. HV1 has completed
three-seed training panels on ZDT3 and DTLZ2, with saved quality and cost audits.
These are diagnostic synthetic problems. qLogEHVI has executed GP fitting,
acquisition and real objective-query batches, including continuation beyond
imported initial observations. Scientific engineering panels keep their original
frozen execution versions. The [same-task software comparison](SAME_TASK_SOFTWARE_COMPARISON.md)
separately checks current integration, complete recovery and finite CPU overhead.

See the [installed-method guide](INSTALLED_METHOD_WORKFLOWS.md) for wheel use
outside the repository. New acquisitions use the `mobo-modern` extra; `mobo`
also permits older backends for the inherited methods.

## Direction-conditioned PSL-HV1

`libmoon.solver.psl.hv1_workflow.HV1PSLWorkflow` reuses the library's
`SimplePSLModel`, Adam optimizer and gradient clipping. Its direction sampler
follows the author's two- and three-objective angle mapping and applies the
source's componentwise `[0.01, 0.99]` clip without renormalization. A local
NumPy sampler makes recovery explicit; it does not reproduce the authors'
Torch random stream. The network, optimizer and output mapping are the library
adapter, not a complete reproduction of the paper's training configuration.
On RE tasks the author uses three 512-unit hidden layers, versus four 256-unit
layers here. The author's clip norm is 4; the inherited adapter's norm is 1.
The author CLI defaults to SGD with method/problem-specific learning rates;
the adapter uses Adam. These differences can affect updates and final quality.

The caller must provide a finite **minimization-space reference point**. The
input to `generate` is a strictly positive direction, not necessarily an L1
simplex weight. Its magnitude and the model's direction input both matter;
do not silently normalize it on behalf of a caller. The saved configuration
includes the reference, sampler, seed and `variant`.

- `variant='author'` follows the inspected public implementation: for two
  objectives it uses the positive-radius power branch only for `rho > 0`,
  and for three objectives it uses the cubic branch even when `rho < 0`.
- `variant='paper'` follows the paper's piecewise expression: `rho**m` when
  `rho >= 0`, otherwise `rho`. The two variants differ at the two-objective
  zero-radius gradient and at negative radius for three objectives.

The two inputs to `hv1_loss` are already supplied objective vectors and
directions; it neither invokes a model nor evaluates an objective function:

```python
import torch
from libmoon.solver.psl.hv1_workflow import hv1_loss

objective_values = torch.tensor([[0.5, 0.0]], dtype=torch.float64, requires_grad=True)
directions = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
loss = hv1_loss(objective_values, directions, [1.0, 1.0], variant='author')
loss.backward()
```

Construct `HV1PSLWorkflow(problem,
identity=..., reference=..., variant=..., seed=...)`; `step()` calls the model
and problem, while `generate()` calls the model and `predict()` also calls the
problem. `save()` and `load()` use a distinct HV1 schema and preserve the
model, optimizer and sampler state. The existing `ConditionalPSLWorkflow`
implementation and its old checkpoint schema remain available. Post-update
recovery retains the model, Adam state, angular sampler and completed history;
loading requires the same numerical runtime and problem contract.

Both HV1 and the LS/Tche conditional workflow accept `device='cpu'` (default)
or `device='cuda:0'`. Model initialization and the saved NumPy preference
stream are retained; objectives must return differentiable Torch tensors on
the input device. GPU use does not make a NumPy-only engineering callback
differentiable. CUDA training recovery checks the device, numerical backend,
GPU class and deterministic/TF32 settings. EPO/PMGDA training recovery remains
CPU-only in this workflow.

For a predictor on another device, construct the same workflow and call
`load_for_inference('final.pt')`. This restores model weights and checks the
problem, bounds, method and reference contract. It permits `generate` and
`predict`, while refusing training updates and training-checkpoint export.
Use ordinary `load` for a same-runtime continuation with Adam and sampling
state. A successful CPU predictor reload does not prove cross-device training
trajectory equality.

Method sources: [NeurIPS 2023 paper](https://papers.nips.cc/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf),
[author implementation](https://github.com/xzhang2523/hvpsl/blob/3b7a2bf8e6e51c922ed6255ddf3f58f8511118bb/hvpsl/psl_main.py),
[author angle sampler](https://github.com/xzhang2523/hvpsl/blob/3b7a2bf8e6e51c922ed6255ddf3f58f8511118bb/hvpsl/psl_util.py).

## qLogEHVI in the common MOBO entry

`libmoon.solver.mobo.unified_workflow.run_mobo` accepts `method='qlogehvi'`.
It uses BoTorch's `qLogExpectedHypervolumeImprovement`, a `SingleTaskGP`,
standardized outcomes, Sobol QMC sampling and joint batch acquisition
optimization. The caller supplies the same minimization-space bounds,
reference, initial unit design and total vector-query budget used by the other
MOBO methods. The adapter converts the observed objectives and reference once
to BoTorch's maximization convention. These are complete-pipeline settings;
they do not claim a single-factor comparison to the inherited sklearn GP.

Optional `solver_options` contains positive integer `mc_samples`,
`num_restarts`, `raw_samples` and `maxiter` (defaults 128, 10, 512 and 200).
`maxiter` is an acquisition optimizer iteration setting, not a wall-clock
limit. Versions without the required acquisition raise an explanatory import
error when the backend is needed; BoTorch 0.11.3 has the required class.

The public acquisition workflow also accepts `device='cuda:0'` and
`init_batch_limit=8` in `solver_options`. It keeps GP inputs, standardized
outcomes, partitioning and acquisition on that device in float64. The optional
initializer limit splits raw candidate scoring into smaller batches; it does
not reduce the MC sample count, raw candidate count, restart count or optimizer
iteration budget. Fit/acquisition timings synchronize CUDA before recording
elapsed time. The objective callback still receives physical-coordinate NumPy
arrays, so a cheap or external CPU oracle can accompany GPU GP fitting.

The following is a **checkpoint-only interface example using already available
observations**. The callback deliberately fails if queried. `stop_after=2`
stops at the imported-initial boundary, so neither a GP nor an acquisition is
constructed and no objective is queried:

```python
from libmoon.solver.mobo.unified_workflow import run_mobo

def no_query(_):
    raise RuntimeError('This example must not query an objective')

run_mobo(no_query, method='qlogehvi', identity='saved-fixture',
         bounds=[[0., 0.], [1., 1.]], n_obj=2, reference=[3., 3.],
         seed=1, budget=4, batch=1, initial_design=[[.1, .2], [.3, .7]],
         initial_observations=[[.2, .8], [.3, .7]],
         initial_source='declared-saved-fixture', output='qlog-prefix', stop_after=2)
```

Imported rows consume the same per-method budget but are recorded as reused,
not new callback attempts. The caller must establish the true identity and
pairing of any reused design and observations. A fresh output directory is
required. Batch checkpoints contain the observations, options, random state
and journal; an unresolved or failed query prevents silent replay. At
`resume_mobo` past the initial boundary, the adapter refits its GP,
optimizes acquisition and calls the objective; only a completed batch commits a
new checkpoint. The current checkpoint schema is `libmoon.qlogehvi.v2`, which
binds the selected device and CPU/CUDA random states in addition to the
numerical runtime. Same-device GPU continuation has been checked against a
continuous real-GP fixture in a fresh process on A100. The query-free example
above is distinct from actual query-batch continuation. Software recovery
checks and partial RE35 runs do not establish a completed quality comparison.

An old v1 checkpoint requires its frozen native reader for direct continuation.
To move an immutable committed prefix into a new runtime, first validate it
using that reader and retain the returned runtime and state digest. Then call
`qlogehvi_workflow.bridge_qlogehvi_checkpoint` with that exact
`expected_source_runtime`, `expected_source_digest`, a fresh output directory,
and the selected `device`. The bridge validates the query journal and retains
the observations without calling an oracle. Its transition receipt records
the old/new runtime and explicitly declines equality of future CPU/GPU search
trajectories. It does not replace a native-source validation receipt or change
the scientific query budget.

Method source: [BoTorch 0.11.3 qLogEHVI](https://github.com/meta-pytorch/botorch/blob/v0.11.3/botorch/acquisition/multi_objective/logei.py).
