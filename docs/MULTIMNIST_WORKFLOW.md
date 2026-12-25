# MultiMNIST: local data, evaluation and portable models

The data loader supports the author's36×36 two-label arrays and preserves the
supplied pixel units. The named `pmtl_2019` network follows
[ParetoMTL@0407f354](https://github.com/Xi-L/ParetoMTL/blob/0407f354407444f48e405da41950b1b19bc56ce8/multiMNIST/model_lenet.py):
9×9 first convolution,10/20 channels,500 flattened features,50 hidden units and
two ten-class heads. `legacy` retains the older tensor names/shapes.
Neither option is a universal arbitrary-network adapter. Use the
[external neural templates](CUSTOM_NEURAL_WORKFLOW.md) to own a different model.

## Select data and evaluation explicitly

Pass an NPZ path or directory to `MultiMNISTData` / `get_dataset`.
`mnist`, `fashion` and `fmnist` retain their dataset identities. Training and
validation need only `trainX` and `trainLabel`; the loader does not decode test
members for these routes. `split='test'` explicitly needs `testX`/`testLabel`.
A deterministic row split uses `val_size` and `split_seed`, defaulting to.1/42.
`val_size=0` keeps all training rows and disables validation.

Images may be(N,1296), (N,36,36) or(N,1,36,36); labels are integer(N,2) digits.
Arrays must be finite and pixels are cast tofloat32 without normalization.
The trusted legacy four-array pickle format remains supported and necessarily
decodes all four arrays. Prefer NPZ for training-only access.

```python
from libmoon.util.mtl import get_dataset
train = get_dataset('mnist', data_root='development.npz', val_size=.2)
validation = get_dataset('mnist', type='val', data_root='development.npz', val_size=.2)
```

## Legacy gradient-solver user flow

The CLI defaults to training-side validation and downloads nothing:

```bash
python examples/multimnist_workflow.py --data-root development.npz --output-dir result --method ls --epochs 1 --batch-size 256 --evaluation-split val --val-size .1
```

`--method shared-mgda` reuses the existing minimum-norm core on shared parameter
gradients. LS retains an efficient weighted-loss backward. Both use actual
partial-batch sample counts for epoch losses; evaluation is independent from
training losses. Outputs are `result.json` and a portable inference bundle.
This legacy flow saves model weights for inference, not a training checkpoint.
Use a small explicit CPU budget for installed-user qualification; choose the
checkpoint trainer below for CUDA training and recovery.

The Python `run_workflow` and `GradBaseMTLSolver` preserve their historical
`evaluation_split='test'` default. Pass `'val'` for training-side evaluation or
pass `evaluation_split=None` to the solver to avoid loading evaluation data.
A solver without an evaluation split needs an explicit loader for `evaluate`.
The command-line default differs deliberately from the legacy function default.

## Full epoch checkpoints

`MultiMNISTTrainer` owns the specified network/optimizer/method state and local
samplers. Use its public API for training and complete-epoch recovery:

```python
from libmoon.model.multimnist_training import MultiMNISTTrainer
trainer = MultiMNISTTrainer('ls', seed=0, device='cuda', batch_size=256)
trainer.train_epoch(train)
context = {'data': 'identify-your-data-and-split', 'purpose': 'development'}
trainer.save_checkpoint('epoch1.pt', context=context)
restored = MultiMNISTTrainer('ls', seed=0, device='cuda', batch_size=256)
restored.load_checkpoint('epoch1.pt', expected_context=context)
```

Method identities, shared/private rules and numerical variants are specified
in [the supervised method guide](UNIFIED_IMAGE_METHODS.md). A method's existence
does not imply the same scientific evidence for every dataset or backend.
Recovery saves the model, optimizer, applicable method state, counters and
random/sampling state; it requires the recorded implementation/configuration
and a complete epoch boundary. Restore an interrupted epoch from its last
valid boundary. The LS/MGDA baseline identity remains inherited.

## Installed CPU round trip

Copy `examples/multimnist_installed_cpu.py` outside the checkout after installing
the matching wheel. Leave `PYTHONPATH` unset. It uses public APIs:

```bash
python multimnist_installed_cpu.py --phase train --data-root development.npz --output-dir prefix --method ls --train-rows 17 --evaluation-split val --val-size .2
python multimnist_installed_cpu.py --phase resume --data-root development.npz --output-dir resumed --previous prefix --method ls --train-rows 17 --evaluation-split val --val-size .2
python multimnist_installed_cpu.py --phase infer --data-root development.npz --output-dir predicted --bundle resumed/bundle --evaluation-split val --val-size .2
```

The small CPU prefix is an engineering example. Train/resume phases compare
complete state in independent processes; inference has zero optimizer updates.
The default evaluation route uses a partition of training rows. Explicit
`--evaluation-split test` consumes the supplied test arrays; it does not infer
whether a caller's file has a development or official-test provenance.

## Independent prediction

```python
from libmoon.model.multimnist_predictor import MultiMNISTPredictor
predictor = MultiMNISTPredictor.load('resumed/bundle', device='cpu')
logits = predictor.predict(images_nchw_float32, batch_size=256)
```

Prediction needs a model bundle and inputs, with no dataset or optimizer.
Both output arrays have shape(N,10), preserving row order. Evaluation adds
sample-weighted CE/accuracy and rejects empty data. The bundle records actual
architecture, tasks, weights and optional provenance; unknown provenance is
reported as unknown. Its preprocessing preserves supplied arrays.

Source-specific examples, full checkpoints and frozen scientific execution
packages retain their own data-scale and model identities.
