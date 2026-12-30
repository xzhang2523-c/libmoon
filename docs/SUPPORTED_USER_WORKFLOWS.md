# Current user workflows

Choose a workflow by the information your problem supplies and the output you
need. The methods below reuse published algorithms; their preferences,
assumptions and experimental budgets are not interchangeable.

Install a wheel built from the same source revision as the scripts and docs you
use. The development package version is still `0.2.2`; older packages with that
version have different contents. These additions are not a new package release.
A source commit and its built artifact identify a development version.

Use the [current software evidence map](CURRENT_SOFTWARE_EVIDENCE.md) to match
the candidate, installed-user checks, CPU/CUDA qualification and historical
scientific results. Each record retains its executed version and scope.

| User task | Public entry | Optional dependencies | Saved state / output |
|---|---|---|---|
| Optimize differentiable objectives | `GradAggSolver`, EPO/PMGDA and documented gradient solvers | Base install | Decisions, objective vectors, preferences, stopping reason and histories |
| Supply your own differentiable problem or gradient rule | `GradientCallbackSolver` | Base install | Solver results; the user owns the problem and callback |
| Train and consume a conditional Pareto-set model | `ConditionalPSLWorkflow`, `HV1PSLWorkflow`, `HV2PSLWorkflow` | Base install | Predictor, optimizer, condition sampler and update state |
| Generate an image classifier from a condition | MultiMNIST PSL aggregation, HV1/HV2 and EPO/PMGDA workflows | `images` for named image loaders | Conditional model, method/sampling state and inference entry |
| Optimize expensive deterministic objectives | `run_mobo`, `resume_mobo`; inherited methods and qLogEHVI/qLogNParEGO | `mobo-modern` for modern acquisitions | Observations, attempted-query journal, method state and query-indexed metrics |
| Search using objective values only | `run_value_only`, `resume_value_only`, `observed_front` | `value-only-ea` | Query archive, pending offspring, backend state and nondominated observations |
| Train continuous-control multiobjective policies | Installed PG-MORL, MORL/D and CAPQL modules | `morl-baselines` | Policy archive or conditional actor, replay/method state and interaction ledger |
| Use continuous-action GPI-LS | `GPILSTraining`, `GPILSPredictor` | `morl-gpils` | Iteration-boundary learner/support state, prediction and counted evaluation |
| Use your own neural network and task losses | Existing MGDA/FAMO cores in a user-owned loop | Base install | User-owned model, optimizer, method, sampler and predictor state |
| Train two semantic CIFAR task groups | `CIFAR100GroupedMOO`: LS/Tche/PMGDA/MGDA/EPO | `images` | Complete epoch recovery, validation metrics and portable known-task prediction |
| Apply conditional HV2 to two CIFAR task groups | `CIFAR100ConditionalHV2`, `conditional_hv2_update` | `images` | Conditioned model and one update; the caller owns the loop and recovery ([details](CIFAR100_CONDITIONAL_HV2.md)) |

Gradient and PSL paths minimize objectives; MORL evaluates raw vector returns
under its reward-maximization contract. Scalarization weights, EPO/PMGDA target
rays and HV1/HV2 angular conditions have different meanings.

## Install in a separate user environment

Build a wheel in a packaging environment, then install it into a fresh Python
3.11 environment. The [installed-method guide](INSTALLED_METHOD_WORKFLOWS.md)
contains full commands. Select only the optional groups you need:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install '/path/to/libmoon-0.2.2-py3-none-any.whl[mobo-modern,value-only-ea]'
python -m pip check
```

For the full MORL dependency stack, use Linux or WSL. On Ubuntu/Debian, install
`build-essential` and `libgmp-dev` before building `pycddlib==2.1.6`, then install
the wheel with `morl-baselines` or `morl-gpils`. Adding an old `site-packages`
directory to `PYTHONPATH` is not a clean installation. Windows CPU support for
base/modern-MOBO workflows does not imply a verified Windows build of the full
MORL dependency stack.

Run user programs outside the checkout without an editable LibMOON install or
source `PYTHONPATH`. Confirm that `libmoon.__file__` points into the new user
environment. The finite checks below need no archived scientific checkpoint.

Adult, Credit and COMPAS CSVs are not included in new wheels or source
distributions. Supply the data separately through `data_root` (or the explicit
path required by a workflow); missing files are reported to the caller.

## Check the installed workflows

Use the script from the matching source distribution or checkout; the imported
library must be the installed wheel. From an outside-repository working directory:

```bash
python -I /path/to/libmoon/scripts/validate_method_installation.py \
  --output /path/to/new-software-check \
  --with-value-only --with-morl --with-gpils
```

This performs finite CPU updates and analytic callback queries, fresh-process
PSL/CAPQL/GPI-LS recovery, real GP/acquisition steps and value-only mid-batch
recovery without replaying committed queries. It records software qualification,
not benchmark performance, and does not read a named data set or resume an
archived experiment. Optional flags require their dependencies; retain the
command log and any incomplete output on failure.

For an external problem/callback, see
[`examples/custom_problem_and_method.py`](../examples/custom_problem_and_method.py).
For a user-owned model/loss loop, copy
[`examples/custom_neural_workflow.py`](../examples/custom_neural_workflow.py)
outside the checkout. Analytic/generated inputs demonstrate interfaces and do
not establish real-data quality.

## Coverage of the recorded evaluations

| Workflow | Accepted cases | Interpretation |
|---|---|---|
| Finite-set MOO | 83/84 on RE21 and RE37 | RE37 EPO seed 0 stopped at an infeasible subproblem |
| Engineering PSL | 34/36 plus a separate 12/12 author-configuration check | RE37 EPO seeds 0 and 2 stopped at infeasible subproblems |
| MultiMNIST | 8 methods and 24 conditional models | Validation split, 21 conditions per model |
| Grouped CIFAR-100 | 5 methods and 63 fixed models | Known task ID, official test split. Conditional HV2 remains a separate development check |
| Engineering MOBO | 96 paths over four tasks | 160 charged objective vectors per path, including 32 shared initial points |
| Adult MOBO | 18 searches with 18 paired held-out evaluations | Candidates fixed using validation data only |
| Value-only | 27 histories over three tasks | 300 queries per history, duplicates charged |
| PG-MORL, MORL/D and CAPQL | 63 paths across seven environments | Method-specific outputs and costs |
| GPI-LS | 12 paths across HalfCheetah-v2, Hopper-v3, Swimmer-v2 and Walker2d-v2 | Three seeds each. The other three environments have no equivalent result in this panel |

See the [result index](EVALUATION_RESULTS.md), [RE37 diagnostic](RE37_EPO.md)
and [model-level CIFAR-100 results](CIFAR100_GROUPED_RESULTS.md). Historical
experiments retain their own code and runtime versions.

## Detailed contracts

- [Gradient API](API_REFERENCE.md), [custom problems](EXTENDING_LIBMOON.md)
  and [user-owned neural models](CUSTOM_NEURAL_WORKFLOW.md).
- [Online MOO](API_REFERENCE.md#online-moo) with OMD-TCH and AdaOMD-TCH.
  Build from this checkout to run the [VLMOP1 example](../examples/online_tch.py).
- [Inherited PSL](INHERITED_PSL_MOBO_WORKFLOWS.md), [HV1](PSL_HV1_QLOGEHVI.md),
  [HV2 implementation](../libmoon/solver/psl/hv2_workflow.py),
  [image PSL](MULTIMNIST_CONDITIONAL_PSL.md) and
  [image EPO/PMGDA/HV2](MULTIMNIST_PSL_PREFERENCE_EXTENSION.md).
- [Modern MOBO](QLOGNPAREGO.md), [counted MOBO](MOBO_BOUNDED_WORKFLOW.md)
  and [value-only evolutionary methods](VALUE_ONLY_EA.md).
- [MORL contracts](MORL_BASELINES.md) and [GPI-LS](GPI_LS_WORKFLOW.md).

An experimental module does not become a supported method by existing in a checkout.
