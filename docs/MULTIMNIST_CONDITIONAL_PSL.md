# Conditional MultiMNIST PSL

`MultiMNISTPSL` trains a preference-conditioned hypernetwork with LS, Tche or
the author variant of PSL-HV1. It reuses the library's `HyperNet` and
`LeNetTarget`, with convolution kernels 9 and 5 and the default hidden widths
100 and 50. The generated target has two ten-class heads. Ordinary
independent MultiMNIST task models are a different workflow.

HV2, EPO and PMGDA use the same generated classifier through
[`MultiMNISTPreferencePSL`](MULTIMNIST_PSL_PREFERENCE_EXTENSION.md).
Build and install a candidate containing these modules before running the
examples from outside the repository:

```bash
python -m pip install build
python -m build --wheel
python -m pip install dist/libmoon-0.2.2-py3-none-any.whl
```

The package version alone does not identify the source revision of a local
candidate. Older wheels may not contain these workflows.

LS and Tche draw simplex weights from Dirichlet(1,1). HV1 draws angular
directions using `sample_angular_directions` and calls the existing `hv1_loss`.
HV1 directions are not LS weights. Gradients flow through the generated
convolution and head weights into the hypernetwork. These three scalar losses
do not require a task-gradient combination in generated-weight space.

```python
from libmoon.problem.mtl.loaders.multimnist_loader import MultiMNISTData
from libmoon.solver.psl.multimnist_workflow import MultiMNISTPSL

rows = MultiMNISTData('mnist', 'train', root='/data/author-multimnist.npz')
trainer = MultiMNISTPSL('hv1', 0, device='cuda:0', reference=(3., 3.))
while trainer.completed_epochs < 1:
    facts = trainer.train_dataset_step(rows)
trainer.save('/results/image-psl.pt', context={'data_split': 'my-fixed-training-split'})

continued = MultiMNISTPSL.load(
    '/results/image-psl.pt', device='cuda:0',
    expected_context={'data_split': 'my-fixed-training-split'})
predictor = MultiMNISTPSL.load(
    '/results/image-psl.pt', device='cpu', inference_only=True)
left_logits, right_logits = predictor.logits(rows.X[:8], [.3, .7])
```

The loader preserves author pixels. The workflow explicitly scales by 1/255;
avoid normalizing them again before calling it. Default Adam has learning
rate 1e-4, no weight decay and no gradient clipping. Each update uses one
condition by default. `conditions_per_update` can average several independent
condition losses in one optimizer step, with the actual forward cost reported.

Checkpoints preserve the model, Adam, the condition sampler, CPU permutation
and cursor, sample counts, and the Torch CPU/CUDA and Python random states
used by this workflow. Saving after a failed update is rejected. Training
continuation requires the same device type and frozen execution profile.
`inference_only=True` permits CPU prediction of a CUDA checkpoint and prevents
continuation or exporting it as a new training checkpoint. Same-device
recovery is separate from cross-device future-training equivalence.

New checkpoints use schema `libmoon.multimnist_psl.v2`. Before training load,
the reader checks the recorded Python/OS/architecture, Torch build, NumPy,
CPU dispatch or CUDA hardware class, numerical threads, determinism/cuDNN/TF32
flags, and relevant LF-normalized source signatures. EPO/PMGDA additionally
record solver versions/options and their effective core parameters. A mismatch
is rejected for training; `inference_only=True` can still consume the predictor.
The saved sampler, model and Adam state are restored only after these checks.

The contract covers those recorded fields. Callers must preserve data identity
and preprocessing through `expected_context`, keep the process configuration
fixed during updates, and retain any driver/simulator/data conditions outside
the recorded fields. Matching metadata alone is not a bitwise trajectory proof.

Historical v1 image checkpoints remain readable for inference. To continue a
historical training run, use its preserved v1 reader and execution profile;
the new reader does not invent missing provenance or upgrade a v1 state to a
v2 training certificate. Existing model results and numerical gates are unchanged.

The 2026-10-29 application protocol uses a new fixed 108,000/12,000 split of
the author's 120,000 training examples, seeds 0/1/2, batch128 and 20 epochs.
It does not read official test data. It compares fixed-grid validation CE and
accuracy and reports two-dimensional CE-space HV with reference (3,3).
Those values must be identified as this application adaptation; they cannot
replace the original paper's historical MO-MNIST HV values. Existing ordinary
MTL models are retained and do not fill conditional-PSL performance cells.

CPU formula checks and partial-epoch recovery tests use actual networks and
Adam. Finite real-data validation also covers exact same-device recovery,
CPU inference reload and paired initial tensors. Cross-profile logits and
cross-entropy tolerances are separate from exact prediction-count checks:
near ties can change argmax counts while passing a logit tolerance. Preserve
both checks in reproducibility records when changing the execution profile.
Comparison tables use a named common evaluation profile; a cross-profile
integer-count difference is not a failed training job. See
[evaluation and diagnostics](EVALUATION_RESULTS.md) for the observed three
conditions, the fixed-model investigation and the exact scope of each check.
