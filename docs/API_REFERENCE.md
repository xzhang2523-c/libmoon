# Core workflow API reference

Start with the [top-level gradient API](GRADIENT_API.md). It includes
`lm.problem`, `lm.minimize`, `lm.backward` and `lm.register_method`.
For decision problems, prefer `MGDASolver`. The historical `MGDAUBSolver`
retains the same full-gradient implementation. See [method evidence](GRADIENT_EVIDENCE.md).


For conditional PSL, modern MOBO, value-only and MORL entry points, use the
[current user-workflow map](SUPPORTED_USER_WORKFLOWS.md). It links method-specific
state/inference contracts and the installed-wheel checks.

This is a focused reference for the currently documented workflows, not a
complete catalog of every historical module. `K` is the number of solutions or
preferences, `n` the number of decision variables, and `m` the number of objectives.

## Problems

`libmoon.util.get_problem(problem_name, n_var=None, *, n_obj=None, normalize=None, k=None, seed=0, **options)`
returns a registered problem. Inspect `n_var` and `n_obj`, and for bounded problems
inspect `lbound` and `ubound`. The three [STCH-Set problems](MANY_OBJECTIVE_WORKFLOW.md#stch-set)
accept a seed and instance options such as `n_dim` and `protocol`. `problem.evaluate(x)` maps a NumPy array or Torch tensor
of shape `(K, n)` to objective values of shape `(K, m)`.

The 16 RE problems use fixed reference-front scaling by default. Set
`normalize=False` for raw values. The 49 synthetic problems keep their
standard objectives by default. DTLZ, MaF and WFG accept an objective count.
WFG accepts a position dimension `k`. RE91 uses `seed` to control stochastic
responses. See the [catalog and examples](PROBLEM_CATALOG.md) and
[factory source](../libmoon/util/problems.py).

## Multi-objective evolutionary algorithms

`libmoon.solver.moea.solve_moea(problem, method, *, budget=300, population_size=15, seed=0, reference=None, initial_design=None, reference_partitions=None, ref_points=None, constraints=None, backend="pymoo")`
runs one of [13 algorithms](MOEA_CATALOG.md) in `MOEA_METHODS`. Select `backend="libmoon"` for the native implementation. `MOEA_BACKENDS` lists both options.
Use `ref_points` for R-NSGA-II/III search targets, `reference` for hypervolume
and `constraints` for C-TAEA inequalities. The [value-only workflow](VALUE_ONLY_EA.md)
supports replay on continuous box problems.

## Built-in scalarization solver

```python
from libmoon.solver.gradient.methods.base_solver import GradAggSolver

solver = GradAggSolver(
    problem, prefs, step_size=1e-3, n_epoch=500, tol=None,
    agg_name="Tche", record_history=True, hv_ref=[1.1, 1.1],
)
result = solver.solve(x_init)
```

Set `prefs` to `(K, m)` and `x_init` to a compatible Torch tensor `(K, n)` on
the intended device. Use an HV reference appropriate to the problem; the
two-element value above is an example for a two-objective problem. The constructor's
actual default tolerance is `1e-3`; `tol=None` above deliberately uses the full
update budget. Return fields include final `x`, `y`, `n_iter`, `stop_reason`
and optional histories. Final decisions and objectives correspond to the same
state. History timing and disabled-history behavior are described in
[recording modes](RECORDING_MODES.md). The [first-run tutorial](FIRST_RUN.md)
provides a complete executable example with saved-result verification.

## Fixed budgets and early stopping

`GradAggSolver`, `MGDAUBSolver`, `EPOSolver`, `PMGDASolver`, `MOOSVGDSolver`
and `RandomSolver` default to `tol=None`. This disables step-based stopping,
as does zero. Pass a positive `tol` to opt in. The shared Adam loop checks the
largest absolute projected coordinate change across all particles. The directional
PMGDA rule also checks preference feasibility. A small step alone does not
certify Pareto stationarity. For the old threshold, pass `tol=1e-3` explicitly.
Inspect `n_iter` and `stop_reason` with every result.

## Preference-directed EPO and PMGDA

```python
from libmoon.solver.gradient.methods import EPOSolver
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver

epo = EPOSolver(problem, prefs, n_epoch=1000, tol=None,
                record_history=False, hv_ref=reference_point, lp_scaling=True)
pmgda = PMGDASolver(problem, prefs, n_epoch=1000, tol=None,
                   sigma=0.95, h_tol=0.01, record_history=False,
                   hv_ref=reference_point, lp_scaling=True)
result = epo.solve(x_init)
```

Both use `(K, m)` preference rays and `(K, n)` Torch decisions. EPO requires
strictly positive preferences; its importance weights are the reciprocals of
these target-ray coordinates. PMGDA's geometric preference constraint uses a
nonnegative, nonzero ray. The explicit `sigma` and `h_tol` values above match
the packaged PMGDA defaults; passing `None` loads those values from configuration.

The shared solve entry checks finite floating decisions and matching preference
rows before evaluating the problem. Objective tensors must have shape `(K, m)`
on the decision device, including the final evaluation. EPO requires strictly
positive objectives at every evaluated state, including a zero-update result;
an update that leaves this domain raises an error. No automatic objective shift
is applied. PMGDA preserves the decision/objective precision when reading NumPy
preference rays, and validates each ray even when `n_epoch=0`.

`n_epoch` must be a nonnegative integer. Each call starts fresh Adam state and
leaves the supplied initial decisions unchanged. Finite ordered box bounds may
be scalars or vectors of length `n`; the usual interior margin is `1e-5`, capped
at half the interval width so narrow or fixed intervals remain feasible.

`lp_scaling` defaults to `True` for EPO and PMGDA, including their low-level
entry points. Pass `False` explicitly to reproduce the historical raw LP path. Positive scaling of the LP objective and constraint rows changes
their numerical magnitudes; returned variables are checked against the original
constraints. The backend stays the same. Where multiple LP optima exist, the
selected direction and subsequent trajectory can differ.

EPO also accepts `lp_time_limit_ms=1000` in `EPOSolver`, `EPOCore` and
`EPO_LP`. The default is `None`, leaving the native time limit unbounded.
A positive integer sets GLPK's per-LP native time limit in milliseconds;
it excludes Python/CVXPY setup and is not a hard wall-clock deadline for the
whole optimization. A backend that does not certify an optimum raises an error;
no approximate weights or substitute algorithm are silently used. An error with
a configured limit is not proof that timeout was its cause. Use an external
process deadline when a hard end-to-end bound is required.
See [bounded-backend validation](EPO_BOUNDED_SOLVE.md).

EPO sets GLPK's boundary and dual tolerances (`tol_bnd`, `tol_dj`) to `1e-9`.
It uses dual simplex (`meth="GLP_DUAL"`) to avoid false infeasible statuses
observed with tight primal-simplex tolerances at nearly stationary states.
This numerical solve policy prevents slightly infeasible dominance weights near
a rank-deficient Gram matrix. The original LP objective/constraints and the
post-solve feasibility certificate remain unchanged. The optional time limit is
forwarded together with these accuracy settings.

The shared default stopping tolerance is `1e-3`; `tol=None` requests the full
iteration budget. Results follow the common final-state and recording contract
above. For executable CPU/CUDA commands, see the
[synthetic workflow](SUPPORTED_USER_WORKFLOWS.md).
The [method configuration](METHOD_CONFIGURATION.md) specifies the shared Adam
update, MGDA input and endpoint policy, EPO formula, PMGDA subproblems and frozen
benchmark settings. The EPO adjustment repair was validated on CPU against a
pinned author reference and independent high-precision LPs; archived results
retain their original source identity.
The [LP default policy](LP_DEFAULT_POLICY.md) explains numerical validation and
the evaluation transition. Install the corresponding source or
wheel; the package version string alone does not identify this development API.

## User-defined gradient callback

```python
from libmoon.solver.gradient.methods.callback_solver import GradientCallbackSolver

def weighted_gradient(*, jacobian, decisions, losses, preferences, iteration):
    return (jacobian * preferences.unsqueeze(-1)).sum(dim=1)

solver = GradientCallbackSolver(
    problem, preferences, weighted_gradient,
    preference_meaning="linear scalarization weights", hv_ref=reference_point,
    step_size=1e-3, n_epoch=500, tol=None,
)
result = solver.solve(x_init)
```

| Callback argument | Shape / meaning |
| --- | --- |
| `jacobian` | `(K, m, n)` objective derivatives |
| `decisions` | `(K, n)` current decisions |
| `losses` | `(K, m)` current objectives |
| `preferences` | `(K, m)` explicitly interpreted by the callback |
| `iteration` | Zero-based iteration index |
| Return | Finite Torch gradient `(K, n)`, matching decision dtype and device |

Inputs are detached copies. Return a gradient, not its negative: Adam performs
the update before box projection. Supported decisions are float32/float64;
rows must be independent and deterministic. General constraints are unsupported.
See the [complete extension example](EXTENDING_LIBMOON.md) and
[callback implementation](../libmoon/solver/gradient/methods/callback_solver.py).

## Metrics with explicit semantics

| Interface | Input contract | Output interpretation |
| --- | --- | --- |
| [`libmoon.metrics.compute_radar_coverage(client_accuracies)`](problems/federated.md#radar-coverage) | NumPy or PyTorch matrix of shape (models, clients), entries in [0, 1], at least three equally spaced clients in a fixed order | Fraction of the all-ones polygon covered by the union of the models. Higher is better. |
| `libmoon.metrics.preference_ray_report(objectives, preferences, *, epo_tol=1e-4, pmgda_tol=.01)` | Matching `(K, m)` finite arrays; nonnegative, nonzero objective rows; strictly positive target rays | Assigned-ray diagnostics in the original objective coordinates; not a Pareto or coverage certificate |
| `libmoon.metrics.fairness.binary_fairness_report(logits, labels, sensitive, *, threshold=.5)` | Matching one-dimensional finite inputs; labels and groups encoded 0/1; threshold strictly between 0 and 1 | Hard-classification rates and absolute group gaps; undefined denominators remain explicitly undefined |

The fairness function consumes logits, not probabilities. It uses a fixed
threshold and does not fit one. The historical fairness training surrogates
have different definitions; see [fairness evaluation](ADULT_MOBO.md).
Use preference diagnostics for the distinction
between rays and scalarization weights.

## Portable tabular prediction

```python
from libmoon.model.tabular_predictor import TabularPredictor

predictor = TabularPredictor.load("model-bundle", device="cpu")
output = predictor.predict(raw_dataframe, [[0.2, 0.8], [0.5, 0.5]], batch_size=128)
```

Create the bundle with `MTLPSLLoRAModel.save_bundle(path, threshold=.5)` after
training. It contains the model and fitted preprocessing. `predict` accepts
raw rows with the required schema and nonnegative two-column preferences whose
rows sum to one. It returns `logits`, `probabilities` and `predicted_labels`
of shape `(number of preferences, number of input rows)`, plus row positions,
unknown-category counts and the saved threshold.

The predictor reuses fitted preprocessing rather than fitting to prediction
data. Current bundles support the specified float32 M1/rank-5 tabular network.
See [training/export/inference](TABULAR_MODEL_BUNDLE.md) and
[implementation](../libmoon/model/tabular_predictor.py).

For development and validation commands, see Contributing.
## Online MOO

Import `OMDTCH` or `AdaOMDTCH` from `libmoon.solver.online`. Both accept
`(params, preference, *, lr=0.1, dual_lr=0.1, dual="eg", bounds=None, reference=None)`.
Call `step(losses)` on the current differentiable loss vector, then use
`solution()` to read the batch decision without changing the live parameters.
See the [online guide](../readthedocs/guide/online.rst) and
[VLMOP1 comparison](../examples/online_tch.py).

## Finite sets, offline learning and transfer MOBO

| Goal | Entry point | Example |
| --- | --- | --- |
| Optimize K solutions together | `from libmoon.solver.gradient import MosTSolver` | [Eight VLMOP1 solutions](../examples/most.py) |
| Learn from a frozen design table | `from libmoon.solver.psl import DOMOO` | [Offline VLMOP2](../examples/domoo.py) |
| Transfer past observations into Bayesian optimization | `from libmoon.solver.mobo.unified_workflow import run_mobo` with `method="smog"` | [Three related source tasks](../examples/smog.py) |

### MosT

`MosTSolver(problem, n_epoch=200, step_size=0.01, seed=13).solve(x_init)` takes a floating `K × n` starting population. It returns the usual final `x`, `y` and pre-update histories. Optional `prefs` provide the population shape only. The solver assigns objectives by balanced optimal transport and computes a weighted MGDA direction for each solution. It places no ray constraints on the result.

For fewer objectives than solutions, the default augments the original objectives to `4 * K` using fixed Dirichlet mixtures. Set `n_aux=0` for plain MosT. `tau=0` solves the linear transport problem exactly. Positive `tau` enables a local refinement for the row-maximum regularizer. LibMOON+ takes one projected Adam step per transport plan. The [implementation](../libmoon/solver/gradient/methods/most_solver.py) also works as `most` in `libmoon.benchmark`. A nonconvex front such as VLMOP2 can still attract several solutions near the same endpoint. [Paper](https://arxiv.org/abs/2403.04099) · [Authors' code](https://github.com/tianyi-lab/MosT)

### DOMOO

`DOMOO(bounds).fit(X, Y)` learns an offline conditional model. Use `predict(preferences)` for a particular trade-off or `select(count)` for a limited evaluation budget. The [guide](DOMOO.md) specifies the inputs, risk control, candidate pools and outputs.

### Joint Entropy Search (JES)

With the `mobo` extra installed, pass `method="jes"` to `run_mobo` in `libmoon.solver.mobo.unified_workflow`. The [adapter](../libmoon/solver/mobo/jes.py) calls [BoTorch's multi-objective JES](https://botorch.org/docs/tutorials/information_theoretic_acquisition_functions/) to select a batch that reduces uncertainty about both Pareto-optimal designs and their objective values. It supports continuous box bounds and two or more losses to minimize.

```bash
python -m examples.mobo_bounded_workflow --method jes --initial 6 --batch 2 --budget 9 --output build/jes
```

This VLMOP2 example evaluates six initial designs, a joint pair and a final singleton. The [paired benchmark](../results/mobo/reproduction.md#jes) uses `solver_options={"estimation_type": "LB2"}` on all four problems. The callback receives physical coordinates. The reference point only affects the reported hypervolume. Use `resume_mobo` at a completed batch boundary.

| `solver_options` | Default | Role |
| --- | ---: | --- |
| `num_pareto_samples` | 8 | Posterior function draws per batch |
| `pop_size` | 1024 | Sobol candidates per draw, scored by the GP without calling the objective |
| `num_pareto_points` | 8 | Maximum nondominated pairs per draw, at most `pop_size` |
| `estimation_type` | `"LB"` | Full covariance entropy bound or `"LB2"` for its diagonal approximation |
| `raw_samples`, `num_restarts`, `maxiter` | 128, 5, 100 | Initial batch samples, optimization restarts and iteration limit |

BoTorch stacks equal-sized sampled fronts. If a draw has too few nondominated points, JES replays the same draws with a smaller common count. Check `jes_batches` in `result.json` for the retained count, batch size and acquisition value. The acquisition is a lower bound and can be negative.

[Formula and original sources](../academic/black-box.md#jes)

### STAGE-BO and MOCOBO

Use `run_mobo` from `libmoon.solver.mobo.unified_workflow` with a unit-cube initial design, physical bounds and a minimization callback. Both methods support `resume_mobo` and a partial final batch. The HV reference affects reporting only.

- [STAGE-BO](https://proceedings.mlr.press/v306/yang26af.html) (`method="stage_bo"`) selects the largest gap on a sampled surrogate front and maximizes constrained expected improvement. Set `batch=1` for sequential queries. For larger batches, posterior means stand in for pending observations. Use `solver_options` to set `population`, `generations`, `features`, `raw_samples`, `restarts`, `maxiter` or `fit_maxiter`.
- [MOCOBO](https://papers.neurips.cc/paper_files/paper/2025/hash/6de2e84b8da47bb2eb5e2ac96c63d2b0-Abstract-Conference.html) (`method="mocobo"`) seeks a set of `k` designs minimizing the sum of per-objective minima. Set `solver_options={"k": 2}` for a pair with at least three objectives. The default is one. Both the initial design and batch must have at least `k` rows. `candidates` sets the pool size per trust region and `samples` the joint posterior draws. `fit_maxiter` controls the GP fit. Read `result["cover"]["indices"]` as zero-based rows of `observations.npz` and `result["cover"]["loss"]` as their coverage loss.

```bash
python -m examples.mobo_bounded_workflow --method stage_bo --output build/stage
python -m examples.mobo_bounded_workflow --method mocobo --output build/mocobo
```

[Algorithm details and credits](../results/mobo/reproduction.md#stage-bo-and-mocobo) · [Paired results](../results/mobo/README.md#log-hv-difference)

### MOBO-OSD

Call `run_mobo` from `libmoon.solver.mobo.unified_workflow` with `method="mobo_osd"`.
Provide a finite box, a unit-cube initial design, a physical minimization callback
and a reference point in the original objective units. The NumPy/SciPy implementation
uses the base dependencies. [Example](../examples/mobo_osd.py) · [Algorithm](../academic/black-box.md#mobo-osd) · [Results](../results/mobo/README.md#log-hv-difference)

```bash
python -m examples.mobo_osd --seed 1 --budget 24 --output build/osd
```

| `solver_options` key | Default | Meaning |
| --- | ---: | --- |
| `n_beta` | 20 | Search lines |
| `delta` | 1.96 | Confidence half-width in posterior standard deviations |
| `n_points` | 100 | Maximum candidates per local patch, including the representative |
| `n_cells` | 100 | Lines for candidate pruning |
| `cell_capacity` | 10 | Points retained per cell, including observations |
| `maxiter` | 100 | SLSQP iteration cap per restart |
| `fit_maxiter` | 100 | L-BFGS-B iteration cap per GP fit |

Counts must be positive integers. Both line counts must be at least the objective count.
The last batch shrinks to the remaining budget. `resume_mobo` restores the settings.
`result.json` includes `osd_batches` with direction, candidate, fallback and GP fit diagnostics.
If the feasible patches supply too few distinct candidates, uniform draws fill the remaining slots.

### SMOG

Install the `mobo-modern` extra and run `python examples/smog.py`. Use `run_mobo` with the usual target callback, reference, bounds, output directory and query budget. Pass historical data in `solver_options` as shown below.

```python
options = dict(
    meta_tasks=[dict(unit_x=source_x, y=source_losses)],
    fit_steps=60, fit_restarts=3,
    mc_samples=128, num_restarts=10, raw_samples=512, maxiter=200,
)
```

Each source uses unit-cube inputs and raw minimization losses. All tasks must share input coordinates, objective order and compatible loss units. Different tasks may have different sample counts. Target callbacks receive **physical** coordinates. The shared workflow requires at least two initial target designs. Only target evaluations count toward the budget, including the initial design. The run files include the source records, so treat them as data-bearing artifacts.

[SMOG](https://arxiv.org/abs/2601.22131v2) supplies the surrogate. The [adapter](../libmoon/solver/mobo/smog.py) fits a separate multi-output GP to each source, then learns signed weights per source and objective and a residual GP. It accounts for cross-objective uncertainty when transferring the posterior. This implementation uses dense RBF kernels, equicorrelated objective blocks, pooled source standardization and Adam for marginal-likelihood fitting. It supports continuous boxes and uses joint qLogEHVI for acquisition. Large source tasks incur the cost of dense matrix factorizations.

Source fits are cached within a run. `resume_mobo` rebuilds them deterministically from the checkpoint and resumes at a batch boundary. The existing runtime and source checks still apply. Use the original code revision to resume an older qLogEHVI run if its implementation hash differs.

## Finite sets and Pareto set learning

| Entry point | Input and output |
| --- | --- |
| [SURFSolver](../examples/surf.py) | Start with at least two designs. Inspect `weights_history` and `y_history` after each round. |
| [FEREROSolver](../examples/ferero.py) | Supply relative rays or `A` and optional absolute inequalities and equalities in objective space. |
| [FOOPSSolver](../examples/foops.py) | Pass a differentiable scalar `preference(x)` for one decision. `solve(x_init, aux_init=None)` uses projected first-order steps and returns `x`, `y`, `aux`, `y_history`, `gap_history` and `n_iter`. |
| [PMMSolver and ParetoM3Solver](../examples/preference.py) | Pass a scalar function of one decision. `solve(x_init)` returns final designs, objective values and weights per start. |
| [stch_set_loss](../examples/stch_set.py) | Reduce a finite set of objective rows to one differentiable scalar. |
| [select_pom](../examples/pom.py) | Select distinct indices from joint posterior samples of shape `(draws, candidates, objectives)`. |
| [PaLoRA](../examples/palora.py) | Wrap a shared model and interpolate task-specific low-rank updates. |
| [PHN-HVVS, Neural-ES and MOSEL](../examples/psl_methods.py) | Use `phn_hvvs_loss` on objective rows, `NeuralES.evolution_loss` with a black-box callback or `MOSEL.training_loss` on a task batch. |
| [PCD and ParetoFlow](../examples/offline_generators.py) | `fit(x, y).sample(count)` returns continuous designs using only a paired table of minimized losses. |

The examples illustrate the APIs with small workloads. They do not report a
replication of the papers' benchmark scores.
