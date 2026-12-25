# FAMO loss/state adaptation

`MultiMNISTTrainer('famo', seed=0, device='cpu')` selects
`famo_loss_state_shared_clip`. Its state owns task logits and a separate Adam
optimizer. The model follows the existing Adam configuration. Training uses
task losses and a second same-batch forward, without a task Jacobian.

## Fixed source and selected configuration

The author reference is [Cranial-XIX/FAMO, famo.py](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/famo.py)
at `0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9`. The MIT notice,
copyright 2023 Bo Liu, is retained in
[`FAMO-LICENSE.txt`](../libmoon/third_party/FAMO-LICENSE.txt).

| Component | This integration |
|---|---|
| Model objective | Author normalized weighted log-distance objective; normalization denominator detached |
| Task lower bounds | Zero by default; stored explicitly with the task state |
| Task-logit optimizer | Adam, LR 0.025, weight decay 0.01, default betas/epsilon |
| Loss-distance epsilon | Author constant `1e-8`, retained |
| Shared parameters | Model gradient from the FAMO objective, clipped with max norm 1.0 |
| Private heads | Same objective's task-weighted gradients, excluded from shared clipping |
| Model optimizer | Adam, default LR 0.001, betas 0.9/0.999, eps `1e-8`, weight decay 0, no scheduler |
| Post-model loss | Recomputed on the same batch, under `no_grad`, with the model still in training mode |
| Task-state update | Log-loss change drives the task logits' Adam step after the model step |
| Cost path | One weighted backward and two model forwards per update; no full per-task Jacobian |

The author API clips only when a shared-parameter list is supplied; its root
example omits that list and therefore does not clip. This adapter explicitly
passes `model.shared.parameters()`. This selected configuration is distinguished
from that example, rather than called a reproduction of its entire recipe.
`famo_gamma`, `famo_w_lr`, and `famo_max_norm` are keyword options on the trainer;
their values enter the FAMO checkpoint configuration. A max norm of zero disables
clipping. Changing these options defines a different configuration, not a tuning
decision justified by the official test results.

The implementation is
[`FAMOCore`](../libmoon/solver/gradient/methods/core/famo_core.py), also exported
from `libmoon.solver.gradient`. It is a loss/state API, not `get_alpha(J)`.
For model parameters, the effective loss coefficients before shared clipping
are the softmax task weights divided by positive loss distances and normalized
to sum to one. Both heads receive those coefficients, rather than PCGrad's
unweighted private gradients. A simple average of task CE is a different method.

## Update and persistence contract

One complete cycle is:

1. Compute mean task CE from one model forward.
2. `core.backward(losses, shared_parameters=...)`, then step the model Adam.
3. Recompute losses on that same batch with gradients disabled.
4. `core.update(new_losses)` steps the task-logit Adam.

The core detaches and clones the previous losses because only their values are
needed after the model step. It rejects an incomplete/reordered cycle and
nonpositive loss distances. It does not silently move lower bounds or clamp
losses to repair such an input. A checkpoint is allowed only after a complete
model-and-weight cycle at an epoch boundary; no pending graph needs saving.

The epoch checkpoint preserves the model Adam, task logits, lower bounds,
task-logit Adam moments/step, task update count, configuration, model counters
and the existing global/batch RNG. FAMO introduces no task-order randomness.
Its configuration carries `famo_loss_state_shared_clip.v1`. Existing LS/MGDA
and PCGrad configuration/state fields retain their meaning.

The update callback reports pre-update softmax and effective loss weights,
the weighted objective, shared gradient norm before clipping, post-model task
losses, updated logits and task-state counter. It does not present a fixed
scalarization alpha as the FAMO algorithm.

## CPU workflow

Use the [existing data and installed-user workflow](MULTIMNIST_WORKFLOW.md).
With a local file containing 1024 author-train rows and 256 disjoint development
rows in its test keys, run the matching standalone example outside the checkout:

```bash
python -I /work/multimnist_installed_cpu.py --phase train --method famo \
  --data-root /data/development-subset.npz --train-rows 1024 --batch-size 256 \
  --eval-rows 256 --output-dir /work/famo-control
python -I /work/multimnist_installed_cpu.py --phase resume --method famo \
  --data-root /data/development-subset.npz --train-rows 1024 --batch-size 256 \
  --eval-rows 256 --previous /work/famo-control --output-dir /work/famo-resumed
python -I /work/multimnist_installed_cpu.py --phase infer \
  --data-root /data/development-subset.npz --bundle /work/famo-resumed/bundle \
  --output-dir /work/famo-inference
```

The control process performs eight model updates and eight task-state updates
over two development epochs. The resumed process replays four model/state
updates and checks complete checkpoint equality. Inference exports remain
independent of training state and use `MultiMNISTPredictor.load(..., device='cpu')`.
Use new output directories and a CPU-only Torch installation for CPU validation.

Core checks compare the fixed author class, model/loss gradients, state updates
and warm task-logit Adam history. Trainer checks cover shared/private routing,
the second forward, no Jacobian calls and exact recovery. These bounded
development results do not establish benchmark accuracy, GPU behavior or a full
author experiment reproduction. Any formal comparison needs a separately
identified protocol and budget; the six-run LS/MGDA panel and PCGrad evidence
remain separate.
