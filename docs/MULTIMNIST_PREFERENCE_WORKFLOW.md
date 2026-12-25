# MultiMNIST with explicit LS weights and EPO/PMGDA target rays

`MultiMNISTPreferenceTrainer` provides an independent two-task development
workflow using the existing author-network option, objective routing, EPO/PMGDA
cores and inference bundles. The existing LS/shared-MGDA/PCGrad/FAMO trainer
and its completed panels retain their original identities and checkpoints.

The network/data reference is Xi-L/ParetoMTL at commit
`0407f354407444f48e405da41950b1b19bc56ce8`, including its
[author LeNet](https://github.com/Xi-L/ParetoMTL/blob/0407f354407444f48e405da41950b1b19bc56ce8/multiMNIST/model_lenet.py).
The EPO and PMGDA implementations reuse LibMOON's existing, separately audited
cores; see algorithm identities. This adapter's Adam
recipe does not reproduce the author's SGD and scheduler configuration.

The task order is always `[left digit, right digit]`. Inputs below are finite,
nonnegative two-vectors summing to one; EPO requires both entries positive.

| Method | Input | Meaning | Gradient application |
|---|---|---|---|
| `ls` | `weights=[w_l,w_r]` | Minimize `w_l*CE_l + w_r*CE_r` | Weighted loss backward through shared layers and both private heads |
| `epo` | `ray=[r_l,r_r]` | Target the raw loss ratio `CE_l:CE_r = r_l:r_r`; the core uses importance `1/r` | Complete shared/private task Jacobian; certified simplex coefficients combine all parameter gradients |
| `pmgda` | `ray=[r_l,r_r]` | Constrain raw loss distance to the ray using the existing PBI perpendicular distance | Complete shared/private task Jacobian; signed coefficients keep their original scale |

The same two numbers have different meanings across these rows. For example,
LS weights `[.2,.8]` give the right task a larger scalarization coefficient.
The EPO/PMGDA ray `[.2,.8]` requests a smaller left loss relative to right loss.
EPO's importance vector is then `[5,1.25]`. Equal-weight LS minimizes the mean
loss; it is not an equal-loss constraint.

The full author network has 31910 parameters: 30890 shared and two 510-parameter
private heads. Each objective has zero gradient columns for the other head.
For EPO/PMGDA, the two complete task rows are collected from the actual float32
forward graph, copied to CPU float64, and passed to the existing core. The final
float64 combination is cast to the model's float32 gradients. The same task
coefficient therefore applies to its shared and private parameter contributions.
This full-parameter geometry differs from the older shared-parameter MGDA path.

PMGDA coefficients may be negative or fail to sum to one. They are never
clipped, divided by their sum, or forced into a simplex. A negative coefficient
can request controlled ascent for that task, including its private head. A zero
new gradient does not guarantee a stationary Adam parameter when past moments
are nonzero. There is no gradient clipping, loss normalization or objective
shift. EPO receives strictly positive losses; invalid losses raise an error.

The default application optimizer is the existing fixed Adam recipe: learning
rate .001, betas .9/.999, eps 1e-8, no weight decay or scheduler. EPO retains
its existing imbalance threshold 1e-4, scaled LP and no LP wall-clock limit.
PMGDA retains raw PBI distance threshold .01 and sigma .95. These native
thresholds are different mathematical objects. Raw gradient certificates do not
establish convergence of finite stochastic Adam training.

PMGDA also offers `step_policy="directional_backtracking"`. Its method identity
is `pmgda_full_parameter.same_batch_directional.v2`. The core, signed coefficients,
shared/private Jacobian, sigma .95 and raw PBI band .01 stay the same. The updater
uses the transported direction directly, without Adam moments. Starting at the
configured learning rate, it halves trial steps up to 40 times. In correction,
the actual parameter step must decrease the same minibatch's PBI distance with
an Armijo condition. In prediction, it must stay inside the original PBI band
and satisfy the per-loss descent check with caller-dtype roundoff allowance.
An exhausted search restores the parameters and raises before an update is
counted. This iteration budget is not a training time limit.

The condition applies to the unchanged current minibatch. Record raw task losses
and preference distance on a fixed independent training-side evaluation set
separately; an accepted update does not establish independent-set preference
tracking or final convergence. The legacy Adam policy remains the default for
existing callers. A saved checkpoint binds the selected policy and rejects
loading through a different updater.

## Public commands

Install the matching checkout or local wheel. Supply the existing author-derived
NPZ explicitly; data is not distributed in the wheel. This example decodes only
`trainX` and `trainLabel`. Its validation rows come from author training rows,
with no official-test decoding or checkpoint selection.

```sh
pip install .
python examples/multimnist_preference.py --method ls --weights .2 .8 --seed 317 --epochs 32 --device cuda --data-root /data/author-multimnist.npz --output results/ls-w02-w08
python examples/multimnist_preference.py --method epo --ray .2 .8 --seed 317 --epochs 32 --stop-after 2 --checkpoint-at 2 --device cuda --data-root /data/author-multimnist.npz --output results/epo-prefix
python examples/multimnist_preference.py --resume results/epo-prefix/epoch-002.pt --device cuda --data-root /data/author-multimnist.npz --output results/epo-resumed
python examples/multimnist_preference.py --evaluate results/epo-resumed/bundle --device cpu --data-root /data/author-multimnist.npz --output results/epo-cpu-evaluation
```

Use `--method pmgda --ray ...` and new output directories for PMGDA. Every
output directory is exclusive. `--epochs` is the total saved budget;
`--stop-after` is a cumulative completed-epoch boundary. Resume retains the
method, preference, seed, optimizer, total budget and training-side row identity.
There is no automatic restart or wall-clock termination.

Select the finite directional updater explicitly:

```sh
python examples/multimnist_preference.py --method pmgda --ray .2 .8 --pmgda-step-policy directional_backtracking --seed 0 --epochs 16 --checkpoint-at 2 3 --device cuda --data-root /data/author-multimnist.npz --output results/pmgda-directional
```

Resume reads the policy from the saved configuration; do not supply a new policy
alongside `--resume`.

By default the example takes 1024 training and 256 validation rows from a
seeded permutation of the supplied training arrays. To reuse an existing split,
pass both `--train-indices train-indices.npy` and
`--validation-indices dev-holdout-indices.npy`. Indices must be disjoint and
unique. The qualification used the existing development split from 2026-10-17;
the default split generator is a convenience for new user inputs.

The example uses deterministic FP32, TF32 disabled, one Torch thread and
the local MultiMNIST native CUDA convolution backend already qualified with
the k9 author network. Its cuDNN switch is off; the older shape-specific
cuDNN failure remains in its original evidence. This differs from the separate
CIFAR A100 recipe and is not a cross-dataset hardware speed comparison.

`--cudnn` explicitly enables deterministic cuDNN while keeping FP32 and TF32
disabled. Use it only as part of an explicitly bound backend comparison or a
qualified execution recipe. Resume retains the saved backend and rejects an
explicit conflicting flag. Backend differences must be resolved before reusing
a model as a paired baseline; identical seeds alone are insufficient.

## API, checkpoints and inference

```python
from libmoon.model.multimnist_preference import MultiMNISTPreferenceTrainer
from libmoon.problem.mtl.loaders.multimnist_preference_data import load_preference_development

train, validation, identity = load_preference_development("author-multimnist.npz")
trainer = MultiMNISTPreferenceTrainer("pmgda", 317, device="cuda", ray=[.2, .8])
summary = trainer.train_epoch(train)
trainer.save_checkpoint("results/epoch-001.pt", context={"data": identity})

restored = MultiMNISTPreferenceTrainer("pmgda", 317, device="cuda", ray=[.2, .8])
restored.load_checkpoint("results/epoch-001.pt", expected_context={"data": identity})
```

Training checkpoints use `libmoon.multimnist.preference.epoch.v1` and include
configuration, source/runtime identity, model, optimizer, full method diagnostics
and last solve data, update history, counters, global Python/NumPy/Torch RNG,
CUDA RNG and the dedicated CPU shuffle generator. Numerical LP/QP problems are
rebuilt from the next batch; solver objects are not pickled. Only a complete
epoch boundary can be saved after successful finite updates. An interrupted
epoch must be restored explicitly from an earlier completed checkpoint.

The inference export reuses `MultiMNISTPredictor`. It contains model weights
and metadata identifying preference meaning and gradient semantics, without an
optimizer or training RNG. CPU evaluation and logits are saved separately from
training results. Training recovery keeps the original numerical backend;
portable inference may load on CPU.

Independent CPU checks compare EPO's original LP with Decimal reconstruction
and a separate LP backend, and PMGDA correction/prediction directions with
independent optimization/geometry. Actual network tests verify full parameter
layout, unused private columns, weighted private updates, signed transport,
the standard equal-weight LS update and complete epoch recovery. The finite
GPU panel is software qualification on one development seed, not an additional
formal benchmark or a claim that a requested loss ray has been reached.

## Executed finite qualification, 2026-10-24

The existing 1024 author-training rows and 256 training-side validation rows
were reused unchanged. Seed 317, the paired author-network initialization,
batch size 256 and every epoch order were fixed across eight serial RTX 4060
Laptop paths. Each completed 32 epochs / 128 updates:

| Method | Qualified inputs |
|---|---|
| LS | Weights `[.2,.8]`, `[.8,.2]` |
| EPO | Target rays `[.2,.8]`, `[.5,.5]`, `[.8,.2]` |
| PMGDA | Target rays `[.2,.8]`, `[.5,.5]`, `[.8,.2]` |

Each path also completed an independent epoch-2-to-3 continuation. Full saved
state, including model, Adam, method solve state, counters and every RNG, matched
the uninterrupted epoch-3 checkpoint exactly after excluding seven elapsed-time
fields. All eight final inference bundles loaded in separate CPU processes;
maximum normalized logit L2 error was below 5.1e-7 against the original 2e-4
limit, and CE differences passed the original absolute-plus-relative limit.
Predicted classes agreed for every evaluated row and task. Fourteen independent
CPU test cases pass in source and installation; the count denotes unique cases,
not the sum of repeated verification runs.

CPU profiling used the same initialization, first eight epoch orders and batch
size. The following matches updates 9--32, after eight warmup updates. Rates
include the measured update path and its checks, and exclude process/data
startup, checkpoint export and the logging callback.

| Method / input | Single CPU thread, samples/s | RTX 4060, samples/s | GPU/CPU throughput |
|---|---:|---:|---:|
| LS weights `[.2,.8]` | 3795 | 3218 | 0.85 |
| EPO ray `[.5,.5]` | 2542 | 2001 | 0.79 |
| PMGDA ray `[.5,.5]` | 2702 | 2050 | 0.76 |

CPU was faster in this small-network, native-convolution recipe. This finding
does not estimate A100 throughput or larger-batch performance. GPU execution
was verified through changed CUDA model parameters and CUDA gradients. The
complete controller, including CPU profiles, fresh-process recovery and final
evaluations, took 713.47 seconds. It performed 1056 GPU optimizer updates and
96 real-data CPU profiling updates; no old formal training was repeated.

Raw development quality remains mixed: for example, PMGDA ray `[.8,.2]` ended
with left/right CE 4.4764/1.5806 and accuracy 7.03%/44.53% on these 256 rows.
Such endpoints do not establish target-ray attainment or method ranking.
These observations and the original failure records are retained; no threshold
or optimizer setting was tuned in response.

The qualification wheel and checkpoints are retained with their original source
binding. A later metadata-only revision corrects LS's checkpoint description to
`core_dtype=None` and `transport=float32_weighted_loss_backward`; all numerical
training and recovery code is unchanged. Recovery of the earlier training
checkpoints requires their original wheel. Portable inference weights and the
predictor are unchanged across these two candidates. No formal training panel,
official-test evaluation or release was started by this qualification.
