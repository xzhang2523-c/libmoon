# FairGrad CIFAR extension

The independent `libmoon.model.cifar100_fairgrad_runner` preserves the original
four-method runner and its twelve-model final-test requirement. It reuses the
qualified A100 epoch transaction and the supervised FairGrad implementation.
The new study contains only FairGrad, seeds 10/11/12, 100 epochs and 22,500 model
updates per seed. This extension follows an already evaluated CIFAR panel;
it is not a blind pre-test algorithm selection.

Training requires an external execution config, the original paired-input
manifest and three original model initializations. Each epoch checks the saved
batch-order and augmentation hashes from the original panel. The model is the
existing shared CNN with twenty private five-class heads. FairGrad alpha is 1.0;
shared task-count scaling, clipping and private-gradient semantics are described
in [FAIRGRAD.md](FAIRGRAD.md).

The formal path uses FP32, deterministic algorithms, cuDNN enabled and TF32
disabled. It loads only the 45,000-row training and 5,000-row validation splits.
It saves every complete epoch to alternating recovery slots and retains
milestones 25/50/75/100. Interrupted-attempt logs remain in `attempts/` and
explicit recovery accounts for any uncommitted work separately. There is no
automatic restart or elapsed-time termination.

```sh
python examples/cifar100_fairgrad_formal.py train --config seed10.json --pairing PAIRED_INPUTS.json --data-root prepared/data --output results/fairgrad-seed10 --device cuda:0
```

For an interrupted run, retain the same config, data and pairing and add
`--resume` with the existing output directory. A completed matching result is
reused without training. No configuration change or seed replacement is a
recovery operation.

Use a fresh CPU-only PyTorch process for the saved validation replay:

```sh
python examples/cifar100_fairgrad_formal.py verify-cpu --run results/fairgrad-seed10 --data-root prepared/data
```

The original gates remain normalized logits L2 <= 2e-4 and per-task cross
entropy difference <= 1e-5 + 2e-4 * abs(CPU CE). The final three-model roster is
fixed only after all three CPU reload receipts pass. This workflow does not read
official test; test evaluation and scientific acceptance are separate stages.

The 2026-10-24 preparation passed three CPU tests covering the separate formal
scope, full-state recovery after an actual interrupted update, paired model and
epoch-stream checks, and the unchanged CPU reload gates. Existing A100
development and source-parity evidence is reused. Preparation is not a claim that
the three new formal trainings have run.

## Completed terminal evaluation, 2026-10-24

The separately submitted three-model extension completed all 67,500 updates.
All original initial models, 300 epoch input streams and milestone sampler
states were checked; three independent CPU reloads passed the original gates.
Only the fixed epoch100 models were evaluated on official test after explicit
authorization. The earlier twelve-model LS/MGDA/PCGrad/FAMO test outputs were
reused. No model was retrained or selected using these test results.

| Method | Known-task macro accuracy, % +/- sample SD over three training seeds |
|---|---:|
| ls | 71.99 +/- 0.78 |
| mgda | 71.68 +/- 0.14 |
| pcgrad | 72.54 +/- 0.66 |
| famo | 72.24 +/- 0.77 |
| fairgrad | 72.77 +/- 0.64 |

FairGrad has the highest mean accuracy in this fixed panel. Its mean worst-task
accuracy is 43.93%, versus FAMO's 45.33%; the result does not establish uniform
superiority or statistical significance. This extension follows an already
evaluated panel. The three training seeds remain the unit of between-training
variation. Original failures, frozen wheels and protocols remain unchanged.
See terminal artifact identities.
