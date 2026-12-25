# CIFAR-100: twenty known-task classification problems

This workflow routes each image by its known coarse-class task ID to one of
twenty five-class heads. It is a multi-task problem, rather than ordinary
unknown-coarse-class CIFAR-100 classification. The shared CNN has six 3x3
convolutions (32/64/128 channels), GroupNorm and ReLU, two pooling stages and
global average pooling. It has no dropout or BatchNorm running statistics.

This page documents the public development and known-task prediction entry.
Scientific runs and their final-test permissions retain their own frozen source
and data identities. See [method semantics](UNIFIED_IMAGE_METHODS.md) for the
shared/private contracts and call chains for code reuse.
Obtain top-level example scripts from the source snapshot matching the installed
library; wheel installation alone does not install those scripts.

Prepare the official Python archive, with explicit opt-in to downloading:

```sh
python examples/cifar100_mtl.py --data-root ./data/cifar100 --prepare --download
```

Alternatively provide `--archive ./cifar-100-python.tar.gz` instead of
`--download`. The archive must match the official MD5
`eb9058c3a382ffc7106e4002c42a8d85`. Preparation reads the official training
payload and metadata; it does not read or unpack the official test payload.
Each fine class contributes 450 training and 50 validation rows, selected
with split seed 20261019. Channel mean/std are fitted only to the 45,000
training rows after division by 255. The task/local/fine mapping and source
row IDs are saved with the prepared data.

Run an explicit development budget on CUDA for the real prepared training set:

```sh
python examples/cifar100_mtl.py --data-root ./data/cifar100 --output ./runs/ls --method ls --epochs 2 --device cuda:0
```

CPU execution is supported for CPU-specific qualification and small engineering
fixtures; it is not a substitute recommendation for full image training when
CUDA is available. The command above starts a new development run; it is not
needed for an already running formal queue.

The development CLI offers `ls`, `mgda`, `pcgrad`, `famo`, and `fairgrad`.
The Python `CIFAR100Trainer` API also accepts `cagrad`, `nashmtl`, and
`sdmgrad`; its eight method aliases and private-head semantics are documented
in [method semantics](UNIFIED_IMAGE_METHODS.md). A CLI method list and a
Python API method list are different interfaces. All use the same paired model
initialization and per-task shuffle/augmentation streams for the same seed.
Each step uses ten rows from each task, giving 200 rows and twenty observed
mean cross-entropies; 225 steps visit the 45,000 training rows once. Augmentation
is zero padding by four pixels, a random 32x32 crop and horizontal flip with
probability 0.5. Validation has no random augmentation. Missing task losses
are rejected rather than filled with zeros.

LS averages task losses. MGDA uses the existing general simplex minimum-norm
QP on shared-parameter gradients and applies the resulting weights to the
private losses. PCGrad uses the existing randomly ordered float64 projection
core, sums projected shared gradients, and preserves each head's own raw CE
gradient. FAMO uses the existing loss/state path, twenty task logits and a
separate task Adam; shared-only gradient clipping is 1.0. Its second training
forward uses the identical already augmented batch. It does not build a full
task Jacobian. These are the library's explicit adaptations; this CNN and
sampler do not reproduce the original papers' complete training recipes.

The [supervised FairGrad adapter](UNIFIED_IMAGE_METHODS.md) preserves its raw-Gram coefficient
solve, task-count shared scaling, raw private gradients and shared norm clip.
It uses one forward and twenty task backwards. FairGrad's CPU adapter and
two-epoch GPU development evidence are recorded separately from the four-method
study, which retains its separate execution identity.

The Python API is usable independently of the example:

```python
from libmoon.problem.mtl.loaders.cifar100_loader import CIFAR100Tasks
from libmoon.model.cifar100_training import CIFAR100Trainer

data = CIFAR100Tasks("./data/cifar100", "train")
trainer = CIFAR100Trainer("pcgrad", seed=20, device="cuda:0")
context = {"data_identity": data.identity}
trainer.train_epoch(data)
trainer.save_checkpoint("./runs/epoch-001.pt", context=context)
```

An epoch checkpoint saves model Adam, method state, Python/NumPy/Torch random
states, all twenty task shuffle generators and the independent augmentation
generator. PCGrad projection RNG and FAMO task Adam are included. Restore only
under the same configuration/backend and expected data context. A failed or
interrupted epoch requires loading a complete boundary. The additional
`--epochs` budget counts epochs after a supplied `--resume` checkpoint:

```sh
python examples/cifar100_mtl.py --data-root ./data/cifar100 --output ./runs/pcgrad-restored --method pcgrad --seed 20 --resume ./runs/pcgrad/epoch-001.pt --epochs 1 --device cuda:0
```

This development interface adds one epoch in a new output directory. Formal
queue resume instead continues toward the fixed total of 100 epochs in the
original queue and uses the original frozen plan/environment.

Training checkpoints and portable inference bundles are separate. A bundle
contains normalization, the twenty task/local/fine mappings, architecture
metadata and model weights; it contains no dataset or optimizer. Prediction
accepts raw **uint8 NCHW** images plus an integer task ID for every image:

```python
from libmoon.model.cifar100_predictor import CIFAR100Predictor

predictor = CIFAR100Predictor.load("./runs/ls/model_bundle", device="cpu")
output = predictor.predict(images_uint8, task_ids)
# output: logits (N, 5), local_predictions, fine_predictions, task_ids
```

The example also supports a separate prediction process using an input NPZ
with `images` and `task_ids`:

```sh
python examples/cifar100_mtl.py --predict-bundle ./runs/ls/model_bundle --predict-input ./inputs.npz --output ./predictions.npz
```

Validation reports per-task CE, correct counts, denominators, macro accuracy,
minimum task accuracy and task-accuracy quantiles. A short development run
validates the workflow and measures resources; it is not a formal accuracy
comparison. The development loader exposes training/validation only. Frozen formal runners retain their fixed final models and separate test authority;
this development entry does not start them or read their terminal test data.
There is no wall-time termination, automatic retry or automatic publication.

Sources: [official CIFAR dataset](https://www.cs.toronto.edu/~kriz/cifar.html),
[PCGrad](https://proceedings.neurips.cc/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf).
Existing method provenance is documented in `UNIFIED_IMAGE_METHODS.md` and the
third-party notices. CIFAR data is not included in the distribution.
