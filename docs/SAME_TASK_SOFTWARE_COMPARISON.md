# Same-task software workflows and overhead

The finite CPU comparison below uses the same task, initial data or parameters,
precision and work on both sides. It checks the integration and user workflow;
it does not replace the longer solver-quality results. The tested LibMOON base
is commit `1513209`; external versions are BoTorch 0.11.3 and MORL-Baselines
1.3.0. HVPSL uses the author's fixed commit
[`3b7a2bf8`](https://github.com/xzhang2523/hvpsl/tree/3b7a2bf8e6e51c922ed6255ddf3f58f8511118bb).

## Tasks and numerical results

| Task and method | Matched work per software and seed | Observed equality across seeds 0, 1, 2 |
|---|---|---|
| Normalized RE21, HV1 | 32 updates, batch 32; common conditional model and Adam | Exact initial parameters, all final parameters, Adam state, losses, 20 generated decisions and objective vectors |
| Normalized RE21, HV2 | Same outer configuration and work | Same exact agreement |
| Normalized RE21, qLogEHVI | 8 imported observations, then 2 joint batches of 2 | All 12 decision/objective rows exactly equal to the independent direct BoTorch program |
| Source-defined MO-Hopper-v3, GPI-LS with prioritized replay | 2 outer iterations, 128 training steps each; all internal selection counted | Exact actor, target actor, critics, target critics, optimizers, support solutions and interaction counts |

All 24 fresh-process finite continuation controls met their listed algorithm-state
contracts. PSL and GPI-LS compared the saved model, optimizer, sampling and other
recorded training fields against the corresponding continuation. In LibMOON's
three G3 qLogEHVI paths, the primary flow first stopped at ten observations and
then loaded that prefix to reach twelve; the child independently resumed the
same prefix. Those assertions compare `x`, `y`, `rng`, `hv` and `config`, excluding
mutable timing and journal bytes. They are not uninterrupted-vs-resumed controls.
The separate G1/G2 checks in `scripts/validate_method_installation.py` provide that
whole-vs-resumed comparison. All continuation controls replayed the second half
only and are additional computation, separate from the primary timings below.

Within-path PSL recovery includes the saved sampler, optimizer, history and
configuration. Within-path GPI-LS recovery additionally includes the recorded
replay, support search, interaction ledger and learner/selection RNG fields.
That is distinct from the cross-software GPI numerical subset in the table,
which does not assert byte equality of every replay entry across software.

PSL used Adam at 0.001, batch 32, clip norm 1, HV1 reference [1.4, 1.4] or
HV2 ideal [0, 0]. qLogEHVI used FP64 SingleTaskGP/Standardize, the native
fit_gpytorch_mll defaults, QMC 32, two restarts, 32 raw starts, acquisition
maxiter 40 and joint q=2 optimization. GPI-LS used a 32x32 network, replay
capacity 512, batch 16, learning_starts 16, one gradient update per learning
step and one episode per selection weight. These finite common configurations
measure integration overhead; they are not the upstream long-training defaults.

The GPI-LS primary paths each used 256 training interactions. Internal selection
used 212, 1,245 and 325 interactions at seeds 0, 1 and 2, respectively, on both
sides. Reporting only the 256 training interactions would omit material work.
Independent final policy evaluation is not part of these compute timings.

## Configuration differences from the native HVPSL training program

The RE21 task in this comparison is LibMOON's existing normalized objective:
its stored ideal/nadir scaling includes a factor 0.5 on objective one. Both
sides use this exact task. The author's own RE implementation uses loaded
Pareto-front extrema, so the two normalizations must not be silently equated.

The comparison executes the pinned, unedited author `psl_loss` function, loaded
from its AST to avoid unrelated NNI and plotting dependencies. It supplies an
explicit common outer configuration. It is not execution of the author's
complete CLI or a reproduction of its native default training result.

| Setting | Author's native RE training source | LibMOON common-backbone adapter / matched comparison |
|---|---|---|
| Network | Three hidden layers of width 512 | Four hidden layers of width 256; 199,172 parameters on RE21 |
| Output | Sigmoid mapped to the problem bounds | Same output mapping, different backbone |
| Random angles | Global Torch random stream | Independently saved NumPy RandomState |
| Direction mapping | Sine/cosine angles, component clipping [0.01, 0.99] | Same distribution/mapping/clipping, different seeded stream |
| Optimizer | CLI defaults to SGD; method/problem table supplies learning rate (HV1 RE21: 0.1) | Adam, learning rate 0.001 |
| Gradient clipping | L2 norm 4 | L2 norm 1 |
| Checkpointing | The inspected main loop returns a model/loss history and drives plotting; it does not implement full training recovery | Model, optimizer, sampling stream, configuration and step history in a boundary checkpoint |

These are substantive training choices. Existing common-backbone results keep
that identity; they are not relabelled as author-default reproductions. Source:
[`psl_main.py`](https://github.com/xzhang2523/hvpsl/blob/3b7a2bf8e6e51c922ed6255ddf3f58f8511118bb/hvpsl/psl_main.py),
[`PrefNet`](https://github.com/xzhang2523/hvpsl/blob/3b7a2bf8e6e51c922ed6255ddf3f58f8511118bb/hvpsl/model/psl_model.py),
[`angle sampler`](https://github.com/xzhang2523/hvpsl/blob/3b7a2bf8e6e51c922ed6255ddf3f58f8511118bb/hvpsl/psl_util.py).

## What the user supplies and what is saved

| Workflow | Direct upstream user flow | LibMOON user flow |
|---|---|---|
| Conditional PSL | Construct the network and task mapping, sample directions, call the author loss, differentiate, clip and optimize. Complete recovery requires user-maintained optimizer, sampler, history and configuration as well as model weights. | Construct HV1PSLWorkflow or HV2PSLWorkflow with task identity/reference or ideal; step, save/load, and generate. Recovery checks the task/configuration/runtime; inference-only loading cannot resume training. |
| qLogEHVI | Transform minimization data and reference to maximization, construct and fit SingleTaskGP, standardize outputs, construct partition/sampler/acquisition, optimize and evaluate candidates. Persist observations, RNG and configuration, and define query failure/retry policy. | run_mobo/resume_mobo receive raw minimization values, original total budget and optional shared initial observations. The workflow keeps a query journal, counts imported/new/failed attempts, and refuses ambiguous journal replay. |
| GPI-LS | Instantiate the native learner, run LinearSupport selection and policy updates, and retain the outer-loop state. The tested official save/load includes actor, critics, optimizers, support weights and optional replay. It does not fully restore the target actor, outer support search, counters or RNG streams. | GPILSTraining runs the native learner/support loop with a narrowly scoped ordinary-replay compatibility adapter. Its boundary save/load includes target actor, prioritized replay tree, outer support, counters and learner/environment RNG. GPILSPredictor separately consumes saved models. |

The direct controls also implemented complete manual checkpoints and passed
recovery. This is possible with the upstream software; the distinction is the
work a caller must provide. In the executed official MORL-Baselines save/load
control, the actor was exact after loading, while the target actor differed,
the training counter remained zero rather than 256, and outer support solutions
were absent. This describes the inspected 1.3.0 API, not all MORL-Baselines
algorithms or future versions.

LibMOON's GPI-LS adapter fixes the published 1.3.0 ordinary replay's unused
sixth return item; the matched benchmark used unmodified prioritized replay.
The existing ordinary-replay regression is retained separately. Algorithm
learning rules are supplied by MORL-Baselines, not a newly invented GPI method.

## Measured CPU overhead

AMD Ryzen 9 8945HS, local WSL2 Linux, Python 3.11.17, Torch 2.6.0+cpu,
NumPy 1.26.4, SciPy 1.14.1. Recorded Torch, NumPy and SciPy native pools were one
thread: primary pool metadata exists for 23/24 workers and recovery metadata
for 24/24. The repaired qLogEHVI reporter has no measured pool metadata.
Each side/seed ran in a separate process; order alternated by seed. Values are
median [minimum, maximum] seconds across three repetitions. Initialization,
imports, recovery controls and independent evaluation are excluded from the
compute column.

| Matched compute work | LibMOON | Direct author / upstream code |
|---|---:|---:|
| HV1, 32 updates | 0.223 [0.200, 0.272] | 0.294 [0.276, 0.341] |
| HV2, 32 updates | 0.251 [0.196, 0.705] | 0.288 [0.270, 0.300] |
| qLogEHVI, two GP fits and two acquisitions | 2.101 [1.812, 2.319] | 1.952 [1.624, 1.967] |
| GPI-LS, two full outer iterations including selection | 1.664 [1.654, 2.569] | 1.734 [1.692, 2.642] |

For qLogEHVI the persisted flow took 2.431 seconds median with LibMOON versus
1.972 seconds for the manually checkpointed BoTorch control. LibMOON also
computes the saved HV curve, validates recovery contracts and writes a durable
attempt/success journal; the direct control did not implement that journal.
Its JSON checkpoint was about 91.6 KiB plus a journal, versus about 15.0 KiB
for the direct control's binary state. These formats and guarantees differ.
The LibMOON primary flow includes the intermediate stop/load described above;
the direct primary control updates continuously while saving its boundaries.
The difference therefore includes different persistence lifecycles and cannot
be assigned wholly to wrapper or journal overhead. This is an observed workflow
cost, not evidence of a faster acquisition method.

Two neural/GPI boundary saves took median 0.024–0.041 seconds with LibMOON and
0.031–0.035 seconds in the manually completed direct controls. Checkpoint size
was about 2.30 MiB for either matched PSL path and 0.21 MiB for either GPI-LS
path. Fresh-worker peak RSS, including imports and initialization, was about
414–424 MiB for PSL/MOBO and 473–474 MiB for GPI-LS. It is process memory,
not incremental model allocation. One LibMOON qLogEHVI reporter failed after
the path completed: its saved compute timing was recovered without querying
again; peak RSS and warning collection for that row are unavailable (the RSS
summary uses two measured workers for that side).

Both sides load the benchmark's common imports. These RSS values compare the
selected worker workflows; they are not minimum standalone installation or
import footprints of the external projects. The direct GPI worker also runs
the separate native save/load probe, so its peak RSS includes that additional
probe. The memory observations do not establish a matched-allocation ranking.

The workload is small. Most timing ranges overlap, while the two HV1 ranges
do not; HV2 also has a visible outlier. With only three samples per side, no
statistical speed superiority or long-training throughput claim
is made. The useful result is numerical agreement and explicit user/state
contracts at measured finite cost. No GPU was needed.

## Repeating the selected software benchmark

The per-seed measurements
include raw timings, equality checks, physical cost, recovery controls and the
partial native save/load observations. The original candidate remains the
source of these measurements.

Use a qualified Linux CPU installation with `mobo-modern` and `morl-gpils`
dependencies. Obtain the fixed author source above separately; it is not
redistributed by this benchmark. The driver uses a new output directory and
fixed work counts, with no elapsed-time termination:

```bash
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p /path/outside/the/repository
cd /path/outside/the/repository
python -I /path/to/libmoon/scripts/compare_software_workflows.py \
  --author-source /path/to/hvpsl/hvpsl \
  --output /path/outside/the/repository/software-comparison
python -I /path/to/libmoon/scripts/summarize_software_comparison.py \
  --input /path/outside/the/repository/software-comparison \
  --report /path/outside/the/repository/comparison.json
```

The driver retains per-worker results, observations/models, full boundary
states, upstream native API receipts, warnings and recovery results. Its
manual reference classes make the caller's extra recovery work inspectable.
Three seeds here quantify engineering timing variation; they do not establish
converged RE21 solutions or learned control performance. See also
[installed workflows](INSTALLED_METHOD_WORKFLOWS.md) and
[supported user workflows](SUPPORTED_USER_WORKFLOWS.md).

## Regression scope

The added tests exercise full prioritized-replay recovery against the native
GPI-LS outer loop, a separate-process continuation, invalid iteration boundaries,
HV1/HV2 failed-objective diagnostics, and real BoTorch acquisition parity and GP
fit failure before a query. A fix retains HV1's actual failing objectives,
directions, reference and variant; it does not change the training update.

The Linux CPU installed-package suite completed with 1,933 passes and 337 skips.
Whole-library statement coverage was 10,835/13,991 (77.44%), branch coverage
2,736/4,212 (64.96%); the existing exclusions and threshold were unchanged.
Repository-only script tests used source helpers appended after site-packages;
LibMOON itself came from the non-editable candidate wheel. This is separate
from the clean dependency-install qualification. A targeted Torch 2.2.1+cpu /
NumPy 1.26.2 Windows profile completed with 22 passes and one CUDA-only skip.
Two additional real-GP checks passed on that same pinned baseline (24 passes
and one skip across the two non-overlapping test runs).
The full Linux denominator includes more code than the older recorded suite,
so these percentages are a versioned snapshot, not an isolated causal gain
attributed solely to the added tests. This CPU evidence does not replace a
CUDA matrix or establish new hosted-CI status.

### CUDA failure-input recovery

A subsequent Windows check used the same installed candidate package on an
RTX 4060 Laptop GPU, with Python 3.11.9, Torch 2.6.0+cu124 and NumPy 1.26.4.
Nine selected checks passed: the HV1/HV2 failed-objective cases now exercise
both CPU and CUDA, alongside the existing two-/three-objective HV2 controls.
Each failure case performs a real parameter-changing update, records the
nonfinite input, protects the last valid checkpoint, and exactly matches the
next same-device update and complete state after recovery. CUDA cases also
check CPU inference at the existing `rtol=1e-5, atol=1e-6` tolerance.

The test process ran outside the repository against the non-editable wheel;
all 215 package members matched that candidate. Deterministic algorithms were
enabled, TF32 was disabled, and Torch and native BLAS pools used one thread.
The same selected tests on the pinned Torch 2.2.1+cpu / NumPy 1.26.2 Windows
baseline produced six passes and three CUDA skips. These are finite regression
fixtures, separate from the CPU cross-software benchmark and long scientific
training. They do not establish a full CUDA test-matrix or hosted-CI result.
