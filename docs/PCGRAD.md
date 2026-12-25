# PCGrad shared-parameter adaptation

`MultiMNISTTrainer('pcgrad', seed=0, device='cpu')` selects
`pcgrad_shared_sum`. This path projects the shared task gradients, sums the
projected rows and writes that direction to the shared parameters. Each private
head keeps the gradient of its own mean cross entropy, without an alpha or
division by the task count. The optimizer remains Adam at the explicitly
configured learning rate. There is no preference ray, clipping or scheduler.

## Sources and implementation choices

The sources are Yu et al.'s [PCGrad paper, Algorithm 1 and Section 3](https://proceedings.neurips.cc/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf)
and the author [TensorFlow implementation](https://github.com/tianheyu927/PCGrad/blob/c5fbd7c856526373828074f06875230f7f3ee79e/PCGrad_tf.py)
at commit `c5fbd7c856526373828074f06875230f7f3ee79e`. The MIT
notice, copyright 2020 Tianhe Yu, is retained in
[`PCGrad-LICENSE.txt`](../libmoon/third_party/PCGrad-LICENSE.txt).

| Property | Fixed reference | LibMOON adaptation |
|---|---|---|
| Conflict projection | Remove the negative projection onto an original task gradient | Same formula, using immutable original shared task gradients as targets |
| Task order | Paper: random order of other tasks for each task. Fixed TF file calls shuffle without assigning its result, then loops the original stack including self | Paper order: independent permutation of the other tasks per row; independent CPU RNG. For two tasks there is one other task, so the order is unique |
| Zero target | Fixed TF expression divides by its squared norm without a guard | Skip an exactly zero target; no epsilon denominator or normalization |
| Arithmetic | TF operators use tensor dtype | Geometry and sum in float64, then cast to original dtype/device; no per-task rescaling |
| Aggregation | Paper and author implementation sum projected task rows | Sum, never a hidden mean |
| Shared/private layout | Paper Section 3 discusses shared-parameter surgery; TF wrapper flattens the supplied variable list | Explicit shared-only Jacobian. Backpropagate unweighted sum of task losses for heads, then overwrite only shared `.grad` |
| Persistence | Wrapped optimizer manages its own state | Existing Adam/model/counters/RNG checkpoint plus separate PCGrad projection RNG and semantics identifier |

The implementation is
[`pcgrad_core.py`](../libmoon/solver/gradient/methods/core/pcgrad_core.py),
exported as `libmoon.solver.gradient.PCGradCore`, with routing in
[`MultiMNISTTrainer`](../libmoon/model/multimnist_training.py).
`PCGradCore.get_gradient(J)` returns a direction, not simplex loss weights.
The scalar-weight `GradBaseMTLSolver` example remains an LS/MGDA entry; use the
resumable trainer or installed CPU example for PCGrad. The independent core
supports more than two rows; the public MultiMNIST trainer remains two-task.

## CPU training, model export and recovery

Use the existing [data and user workflow](MULTIMNIST_WORKFLOW.md). After installing
the matching wheel, copy `examples/multimnist_installed_cpu.py` from that source
version into a work directory outside the checkout, with `PYTHONPATH` unset.
For a 1024-row development file whose test keys hold training-side development
data, this is a bounded twelve-update check including its resumed branch:

```bash
python -I /work/multimnist_installed_cpu.py --phase train --method pcgrad \
  --data-root /data/development-subset.npz --train-rows 1024 --batch-size 256 \
  --eval-rows 256 --output-dir /work/pcgrad-control
python -I /work/multimnist_installed_cpu.py --phase resume --method pcgrad \
  --data-root /data/development-subset.npz --train-rows 1024 --batch-size 256 \
  --eval-rows 256 --previous /work/pcgrad-control --output-dir /work/pcgrad-resumed
```

The first process saves epoch 1, continues through epoch 2 and saves a control
checkpoint (eight updates). A new process restores epoch 1 and repeats only its
second development epoch (four updates); it checks exact checkpoint equality,
exports an inference bundle and verifies its evaluation. Output directories must
be new. These short-run metrics establish the user workflow, not benchmark
performance. No command downloads data or starts GPU training.

For direct calls, use `trainer.train_epoch(dataset)`;
`save_checkpoint(path, context=...)` saves all training state. A PCGrad checkpoint
includes `method_state` with the projection generator and
`gradient_semantics='pcgrad_shared_sum.v1'` in its configuration. Loading checks
the same method/configuration/context. Existing LS/MGDA checkpoint fields and
configuration are retained. `save_multimnist_bundle(trainer.model, path,
metadata={'method_identity': trainer.method})` creates the separate inference
bundle; `MultiMNISTPredictor.load(path, device='cpu')` needs no optimizer.

The update callback exposes `method_identity`, `projection_orders`,
`conflicting_projections` and `zero_target_skips`. It does not invent an alpha
for PCGrad. Batch shuffling and projection order use different generators.

## Validation and comparison boundary

Core tests cover hand-computed conflict/non-conflict/degenerate cases, three-task
order dependence, immutable projection targets, projection RNG restoration,
shared/private routing and epoch recovery. The finite author comparison executes
the original nested projection-function AST with NumPy operator mappings; it
does not execute TensorFlow's graph, optimizer or random machinery. Differences
in ordering, zero targets and precision are recorded explicitly. A selected
same-state real-batch check is distinct from full author experiment reproduction.

PCGrad's sum convention differs from the frozen LS `(0.5,0.5)` mean convention,
and its private heads are unweighted, unlike shared-parameter MGDA's weighted
heads. No old LS/MGDA result is altered to hide these differences. Any future
formal PCGrad comparison needs an explicitly identified protocol and budget;
the current integration supplies no formal GPU result or superiority claim.
