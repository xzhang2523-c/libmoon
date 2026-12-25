# New methods from an installed wheel

The [current workflow map](SUPPORTED_USER_WORKFLOWS.md) is the entry point for
supported families, optional dependencies and their qualification boundaries.
For matched author/BoTorch/MORL-Baselines workflows, recovery requirements and
measured CPU cost, see [same-task software comparison](SAME_TASK_SOFTWARE_COMPARISON.md).

Use the current source wheel: a published package with the same version number
may predate these interfaces. Build in a packaging environment, then install in
a separate user environment. Python 3.11 is the checked interpreter family.

```bash
python3.11 -m venv /tmp/libmoon-build
/tmp/libmoon-build/bin/python -m pip install build
/tmp/libmoon-build/bin/python -m build --wheel --outdir /tmp/libmoon-wheels /path/to/libmoon
python3.11 -m venv /tmp/libmoon-user
source /tmp/libmoon-user/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install '/tmp/libmoon-wheels/libmoon-0.2.2-py3-none-any.whl[mobo-modern]'
python -m pip check
mkdir -p /tmp/libmoon-user-work
cd /tmp/libmoon-user-work
python -I -c 'import libmoon; print(libmoon.__file__)'
```

The printed module must be in the user environment's `site-packages`. Do not
set `PYTHONPATH` to the checkout or use an editable install for this check.
On Windows, use `py -3.11 -m venv C:\Temp\libmoon-user` and its explicit
`C:\Temp\libmoon-user\Scripts\python.exe` interpreter. CPU HV1 and modern
MOBO have the same Python APIs on Windows and Linux.

`mobo-modern` requires BoTorch >=0.11.3,<0.12; 0.11.3 is the checked backend.
The inherited `mobo` extra keeps >=0.10,<0.12. A dependency resolution that
permits an older backend is not proof that every new acquisition exists.

## PSL-HV1: train, save and continue

```python
from libmoon.util import get_problem
from libmoon.solver.psl.hv1_workflow import HV1PSLWorkflow

problem = get_problem('VLMOP2', n_var=3)
config = dict(identity='vlmop2-d3-demo', reference=[3., 3.], seed=0, batch_size=4)
workflow = HV1PSLWorkflow(problem, **config)
workflow.step()
workflow.save('hv1.pt')
continued = HV1PSLWorkflow(problem, **config)
continued.load('hv1.pt')
continued.step()
decisions, objectives = continued.predict([[.4, .8], [.8, .4]])
```

`step()` performs a model update and calls the problem. `generate()` only
generates decisions; `predict()` also evaluates objectives. Directions are
positive angular directions, not normalized simplex weights. The reference is
in minimization space. See [HV1 semantics](PSL_HV1_QLOGEHVI.md) for paper/author
variants. This small example demonstrates the API, not convergence.

## PSL-HV2: an explicit ideal-gap contract

HV2 uses positive angular directions measured from a caller-supplied ideal,
whereas HV1 uses reference-gap directions. It is another form of the published
HVPSL work, not an alias of finite-set hypervolume-gradient optimization.

```python
from libmoon.solver.psl.hv2_workflow import HV2PSLWorkflow

workflow = HV2PSLWorkflow(problem, identity='vlmop2-d3-hv2-demo',
                        ideal=[0., 0.], seed=0, batch_size=4)
workflow.step()
workflow.save('hv2.pt')
continued = HV2PSLWorkflow(problem, identity='vlmop2-d3-hv2-demo',
                         ideal=[0., 0.], seed=0, batch_size=4)
continued.load('hv2.pt')
continued.step()
decisions, objectives = continued.predict([[.4, .8], [.8, .4]])
```

Every observed objective must be at or above the ideal in the same coordinates;
invalid values are rejected rather than shifted. The generic adapter supports
two or three differentiable objectives. Exact rounded RE35 is outside that
contract; the separate value-only route preserves its discrete variable.

## qLogEHVI and qLogNParEGO: counted queries and recovery

```python
import numpy as np
import torch
from libmoon.solver.mobo.unified_workflow import run_mobo, resume_mobo

torch.set_num_threads(1)
def objective(x):
    return np.column_stack(((x**2).sum(axis=1), ((x-1)**2).sum(axis=1)))

contract = dict(identity='quadratic-demo', bounds=[[0., 0.], [1., 1.]],
                n_obj=2, reference=[3., 3.])
design = np.array([[.1, .2], [.3, .7], [.6, .4], [.9, .8]])
method = 'qlogehvi'  # or 'qlognparego'; choose new output names for each run
prefix = method + '-prefix'
run_mobo(objective, **contract, method=method, seed=0, budget=8, batch=2,
         initial_design=design, output=prefix, stop_after=6)
result = resume_mobo(objective, prefix + '/checkpoint.json', **contract,
                     output=method + '-final')
assert result['charged'] == 8
```

The original budget includes initial, duplicate and failed vector-query
attempts. Explicit saved `initial_observations` with `initial_source` consume
budget without new callback calls. A completed-batch checkpoint retains the
journal and random state; recovery does not replay committed queries. Failed
or ambiguous queries require explicit handling. Output directories must be new.
`stop_after` is a query-count boundary, not a time limit.

qLogEHVI and qLogNParEGO default to CPU and accept explicit CUDA through
`solver_options`; select a device using measured
fit-plus-acquisition cost. A small GP can be faster on CPU. Numerical warnings
should accompany result interpretation. See [qLogNParEGO](QLOGNPAREGO.md) and
[qLogEHVI](PSL_HV1_QLOGEHVI.md) for method and inference contracts.

## PG-MORL, MORL/D and CAPQL

The `morl` extra installs the simulator environment. The separate
`morl-baselines` extra adds the upstream algorithms:

```bash
python -m pip install '/tmp/libmoon-wheels/libmoon-0.2.2-py3-none-any.whl[morl-baselines]'
python -m pip check
python -I -m libmoon.solver.morl.capql_cli --help
python -I -m libmoon.solver.morl.morld_workflow --help
python -I -m libmoon.solver.morl.pgmorl_baselines_workflow --help
```

These are installed modules; copying repository examples is unnecessary.
`examples/morl_*_runner.py` remain compatibility entries for source users.
Full training is explicit, for example:

```bash
python -I -m libmoon.solver.morl.capql_cli --environment MO-HalfCheetah-v2 --seed 0 --device cpu --output /path/to/new-run
python -I -m libmoon.solver.morl.capql_cli --environment MO-HalfCheetah-v2 --seed 0 --device cpu --output /path/to/new-run --resume
```

Default budgets are long experiments. `--help` performs no training. Use a
separate directory per algorithm/environment/seed. The current new-algorithm
runners route HalfCheetah-v2, Hopper-v3, Walker2d-v2, Ant-v2, Hopper-v2,
Swimmer-v2 and Humanoid-v2. Environment routing does not establish completed
training or scientific acceptance for every method/seed. No time-based
termination is added.

The algorithms use MORL-Baselines 1.3.0, MO-Gymnasium 1.3.0, Gymnasium 1.2.3
and MuJoCo 3.3.7. The historical experiments locked upstream commit
`ee60a9bd16a6a77e4d0a28239925ad349ba9bb38`; the PyPI 1.3.0 wheel is not a
byte-identical source archive. The selected CAPQL/MORL-D/PG-MORL algorithm
files match; a shared logging annotation and unrelated algorithms differ.
Use the original frozen runtime for historical exact continuation.

Upstream MORL-Baselines requires `pycddlib==2.1.6`, including when using these
three algorithms. A clean Windows installation without the required C/C++
build tools fails there. Linux/WSL is the recommended full-dependency route;
on Debian/Ubuntu a source build may need `build-essential` and `libgmp-dev`.
Do not bypass dependencies with `--no-deps` and then treat `pip check` as passed.

See [MORL method contracts](MORL_BASELINES.md) for archive output, observation
normalization, actual interaction accounting and the PG-MORL interpolation
limitation. Save/reload and short software checks do not establish policy quality.

## Reproduce installed-user validation

Run the validation script from any directory outside the repository using the
installed interpreter. It clears neither failures nor scientific results:

```bash
python -I /path/to/libmoon/scripts/validate_method_installation.py \
  --output /path/to/new-validation --with-morl --with-gpils --with-value-only
```

It checks the outside-repository working directory, installed import origin,
`pip check`, HV1/HV2 fresh-process post-update recovery,
real GP/acquisition and completed-query-batch recovery for both new MOBO methods,
and optional MORL module commands plus CAPQL fresh-process continuation after a
real optimizer update. `--with-gpils` adds real non-prioritized GPI-LS updates,
fresh-process iteration continuation, CPU prediction and counted evaluation;
install the `morl-gpils` extra first. `--with-value-only` adds NSGA-II, MOEA/D
and Sobol mid-batch recovery with a zero-query reload check and an uninterrupted
control. Small analytic callback queries and simulator steps are
recorded as software validation, independently of any scientific panel.
