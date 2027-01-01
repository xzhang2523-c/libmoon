# CIFAR-100 fixed-final training and evaluation workflow

The formal runner uses the existing twenty-task model and LS, MGDA, PCGrad,
and FAMO implementations. Its fixed comparison panel contains seeds 10, 11 and 12,
100 epochs, 225 balanced updates per epoch and ten images per task per update.
It retains the fixed final epoch; validation does not select a checkpoint.
FairGrad development qualification is separate from this four-method panel.

## Recorded launch and entry points

The twelve-run local queue was launched on 2026-10-19. Its startup receipt at
13:49:10 +08:00 verifies the first LS seed10 CUDA update under frozen plan
`288feb85f08c8b2ac20aa15a935309b418e9864efc7eedbe41e86492d85eb18e`.
This is a dated launch fact; this page does not refresh live progress or claim
final scientific acceptance. See [validation versions](CURRENT_SOFTWARE_EVIDENCE.md).
An existing run continues with its frozen launcher, installed package and
environment; editing this documentation does not change that execution.

Use example scripts from the same source snapshot as the installed library.
Top-level `examples/` scripts are not installed by the wheel. Historical development
builds shared version 0.2.2, so retain the wheel/source identity rather than
assuming the version string establishes that these entry points are present.

| Operation | Entry point | Budget and state semantics |
|---|---|---|
| Prepare train/validation | `examples/cifar100_mtl.py --prepare` | Explicit archive or opt-in download; no official-test payload read |
| Development training/resume | `examples/cifar100_mtl.py` | `--epochs` means additional epochs; explicit `--device`; new output directory |
| Formal queue/resume | `examples/cifar100_formal.py train` | Method, seed and fixed total budget come from the enabled bound plan; resume continues the same queue |
| Portable task-ID prediction | `examples/cifar100_mtl.py --predict-bundle` | Raw uint8 images/task IDs and a bundle; no training-data root needed |
| Fixed-final official test | `examples/cifar100_formal.py test` | Separate terminal operation, after twelve final model identities are fixed |

Commands below document these interfaces for a new setup; they do not restart
or supplement an already dispatched queue. A manual resume requires an
explicit recovery instruction and the original execution identity.

## Epoch execution and recovery

`libmoon.model.cifar100_runner.run_cifar100` adds execution management without
changing a gradient method. A new run directory contains an immutable run
specification, initial weights/full state, per-attempt update logs, complete
epoch records and two alternating recovery slots. Full-state milestones at
epochs 25, 50, 75 and 100 remain permanent. A checkpoint is written and fsynced,
loaded to check its full state and hashed before the committed epoch pointer
changes. The other rolling slot remains the recovery point during a write.

Interrupted attempts retain their logs and exception records. An explicit
resume loads the latest committed complete epoch and checks model, Adam,
method state and all RNG state bitwise. The remaining epoch budget is counted
from that boundary. Update/sample accounting distinguishes committed work
from observed work in interrupted or uncommitted attempts. A hard process
crash can lose its final log record, so observed extra work is a lower bound.
Completed runs are checked and skipped on an explicit queue resume.

Training reads only `CIFAR100Tasks(..., "train")` and `"val"`. Validation runs
at the four milestone epochs; final validation logits and row IDs are retained.
Each completed model is exported as an independent task-ID inference bundle.
The queue invokes a fresh CPU-only process for each final bundle. Its model
identity must match exactly; normalized logits L2 must be at most `2e-4` and
each task CE difference at most `1e-5 + 2e-4 * abs(CE_CPU)`.

An enabled execution plan binds the run list, package, runner, data and runtime.
A candidate with `can_dispatch=false` cannot start a queue; the recorded formal
launch uses a separate enabled frozen plan. Set CUDA environment variables
before importing Torch. For a single GPU, use `CUDA_VISIBLE_DEVICES=0` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` in the bound launch environment. In PowerShell:

```powershell
$env:CUDA_VISIBLE_DEVICES = "0"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
```

In bash, use `export CUDA_VISIBLE_DEVICES=0` and
`export CUBLAS_WORKSPACE_CONFIG=:4096:8`. The formal training CLI selects CUDA;
it has no `--method`, `--seed`, `--epochs` or `--device` flags because the bound
plan supplies the comparison configuration. Execution and recovery interfaces:

```sh
python examples/cifar100_formal.py train --plan ./formal-plan.json --output ./runs/cifar20
python examples/cifar100_formal.py train --plan ./formal-plan.json --output ./runs/cifar20 --resume
```

Queue completion fixes all twelve model identities in `FINAL_MODEL_ROSTER.json`.
Physical training completion and CPU reload are engineering evidence; scientific
acceptance also requires the planned pairing, recovery and final-evaluation audit.
The training command does not automatically run the official test or declare
scientific acceptance.

## Completed A100 panel and offline audit

The separate Linux A100/cuDNN-enabled panel completed LS, MGDA, PCGrad and FAMO
at seeds10/11/12, 100 epochs and 22500 updates per run. Its frozen plan SHA256 is
`cf401d30fc48d4522de0a5b9967cb5e52444272b370e7ccdc593a9ab7de15534`.
It is a fresh panel, separate from the earlier local CUDA queue and its recovery
records. The original wheel and A100 overlay retain their own execution binding.

The offline training/validation audit checked all 270000 update records for
finite numbers and consecutive update/epoch/batch counters, all 1200 committed
epoch records for pairing and aggregation, final model/checkpoint/output hashes,
and the twelve CPU reload receipts. The final saved 5000-row validation logits
were independently converted into per-task correct counts, CE, macro/minimum
and quantile accuracy. Accuracy counts and summaries matched exactly; the maximum
CE discrepancy was `6.661338147750939e-16`. No model was executed by this audit.

Each A100 run has one complete attempt and no interruption, resume, extra logged
update or incomplete log line. Earlier process-recovery qualifications remain
separate evidence. Saved logs do not include complete gradients, so this audit
does not independently reconstruct every MGDA solve or parameter update.

The offline audit initially left official-test evaluation and overall scientific
acceptance pending. The subsequent authorized 2026-10-24 terminal evaluation
completed all twelve fixed models and passed independent metric reconstruction
and overall scientific acceptance for this panel. See the dated identities in
[validation versions](CURRENT_SOFTWARE_EVIDENCE.md). The earlier audit itself did not
read official test or change the frozen plan, thresholds or original results.

## Official test is a separate explicit entry

`prepare_cifar100_test` in `libmoon.problem.mtl.loaders.cifar100_test` verifies
the same official archive MD5 and training-bound SHA256, then reads its test
member. It writes a separate directory. It preserves train-only mean/std and
the original coarse/local/fine mapping and never edits training metadata.
The reader requires 10,000 uint8 images, 100 observations per fine class and
the same twenty five-class task mapping. Each task has 500 test observations.
There is no test download or implicit test loading by training/development.

The evaluation command checks the twelve fixed final model identities and
their training metadata before opening the official test payload:

```sh
python examples/cifar100_formal.py test --roster ./runs/cifar20/FINAL_MODEL_ROSTER.json --training-root ./data/cifar100 --archive ./data/cifar-100-python.tar.gz --test-root ./data/cifar100-final-test --output ./runs/cifar20/test
```

Run this command under the CPU runtime containing the same installed library.
Every model produces test logits/labels/task/source IDs, all twenty task CE,
correct counts, denominators, accuracy and macro/minimum/quantile accuracy.
The summary reports each method's three-seed mean and sample SD, with paired
seed differences relative to LS. Tasks are not treated as independent seeds.
The fixed roster records its consumption directory. Explicit `--resume` reuses
already completed per-model evaluations and verifies their artifacts.

This entry does not choose models, seeds, methods or hyperparameters from test
scores. Runner engineering tests use fixtures. No official test accuracy is
implied by those tests. Workers have no wall-clock termination or automatic retry.

## 2026-10-24 accepted fixed-model official-test results

All twelve epoch100 A100 models completed one CPU-only official-test evaluation,
with the original task mapping and training-only preprocessing. Each model has
10000 test rows, 500 per known coarse task. Values are macro accuracy over the
twenty five-class tasks; ± denotes sample SD across the three training seeds.

| Method | Test macro accuracy | Paired mean difference from LS |
|---|---:|---:|
| LS | 71.99% ± 0.78 percentage points | +0.00 percentage points |
| MGDA | 71.68% ± 0.14 percentage points | -0.32 percentage points |
| PCGrad | 72.54% ± 0.66 percentage points | +0.55 percentage points |
| FAMO | 72.24% ± 0.77 percentage points | +0.25 percentage points |

The fixed-panel scientific acceptance passed after combining the completed
training/validation audit, CPU reloads, fixed-final roster and independently
recomputed official-test outputs. Correct counts and accuracy summaries matched
exactly; maximum task-CE reconstruction difference was `6.661338147750939e-16`.
The original numerical thresholds were retained. No training update or test-based
selection was performed. Three seeds support a descriptive fixed-panel comparison;
task/sample counts are not substituted for independent training seeds.

Original training and evaluator JSON status fields remain immutable historical
records. `SCIENTIFIC_ACCEPTANCE.json` in the separate terminal-evaluation stage
records final acceptance. The roster's adjacent test-consumption marker binds
the unique terminal output directory; it does not change roster/model bytes.
