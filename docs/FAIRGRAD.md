# FairGrad: supervised shared-gradient adapter

The implementation follows the supervised `FairGrad` class in
[OptMN-Lab/FairGrad](https://github.com/OptMN-Lab/FairGrad/blob/b58bce810e57288f7bf2c4c9effb7133b856739a/methods/weight_methods.py),
commit `b58bce810e57288f7bf2c4c9effb7133b856739a`. The
[ICML 2024 paper](https://proceedings.mlr.press/v235/ban24a.html) links that author
repository. Its MIT notice, Copyright 2024 OptMN-Lab, is retained in
`libmoon/third_party/FairGrad-LICENSE.txt`. The repository also has an RL SGD
variant; that variant is not used by this adapter.

For a shared task Jacobian J, the supervised path forms the **raw** Gram
`A = J @ J.T`, starts weights at `ones(m)/m`, and calls SciPy's bounded
`least_squares` on `A @ w - (1/w)**(1/alpha)`. It preserves the author's solver
defaults and positive-domain bounds. It does not normalize A or impose a
simplex constraint on w. The fairness exponent alpha defaults to 1.0 and is not
an EPO/PMGDA target ray or a vector of LS weights.

The CIFAR adapter uses the original task-by-task backward sequence:

- Each task CE backward accumulates its unweighted private-head gradients.
- Shared task gradients are collected, with shared `.grad` cleared after each
  task. The shared replacement is `m * sum_i w_i * grad_shared(loss_i)`.
- Shared gradients alone are clipped to norm 1.0, after the task-count scaling.
  Private gradients are not clipped or multiplied by these utility weights.
- The model optimizer takes one step. There is one forward and m task backwards;
  no extra summed-loss backward and no post-model FAMO update are performed.

`FairGradCore` supports float32 and float64 inputs; it preserves input dtype for
weights. Float64 is an extension to the author's float32 allocation. The actual
CIFAR trainer and author parity checks use float32. The coefficient solver checks
finite positive weights and its return status. Residuals, weight sums, status and
evaluation counts are reported; solver termination is not claimed to certify
Pareto convergence. No alternate method or threshold relaxation is used on failure.

```python
from libmoon.model.cifar100_training import CIFAR100Trainer

trainer = CIFAR100Trainer("fairgrad", seed=20, device="cpu", per_task_batch=1)
# data must be a balanced CIFAR100Tasks training split or balanced subset.
trainer.train_epoch(data)
trainer.save_checkpoint("fairgrad-epoch-001.pt", context={"data": data.identity})
```

The public CLI accepts `--method fairgrad`. Full prepared CIFAR data contains
45,000 training rows; its explicit `--epochs` budget executes complete epochs.
CPU development qualification uses a separate fixed two-row-per-task subset.

The inherited complete epoch checkpoint contains model/Adam state and all data,
augmentation and global RNG streams. FairGrad adds its configuration and call
counter. It restarts coefficient optimization uniformly on every batch, so it
has no task-weight Adam, learned warm-start state or method-specific RNG. Restore
requires matching configuration and data/protocol context.

The source inspection and finite CPU checks establish adapter semantics. They
do not reproduce the paper's CelebA, dense prediction, QM9 or RL experiments.
FairGrad retains a separate execution binding from the original four-method CIFAR panel. The later fixed three-seed extension completed scientific acceptance; its official-test comparison is reported in the formal workflow.

The [versioned validation record](CURRENT_SOFTWARE_EVIDENCE.md) additionally records
two real CIFAR GPU development epochs, complete GPU state restoration and
independent CPU bundle evaluation. A fixed twenty-task CPU batch at the saved
epoch1 model agrees exactly with the pinned author's coefficients and
shared/private gradients, with no model update. These checks retain the same
method configuration and numerical gates.

The later A100/cuDNN development qualification completed two paired paths at
seed10: 450 continuous updates and 225+225 updates with a fresh process at the
epoch boundary. Final complete states matched exactly. Both fresh CPU reloads
passed, with normalized logits L2 `2.0698869782516252e-7` against the unchanged
`2e-4` threshold. The original failed four-slot package omitted the paired weights;
that failure is preserved separately from the corrected two-GPU execution.
This qualified the development path. The later three-seed formal extension completed 67,500 updates, three CPU reloads and explicit official-test terminal evaluation under the unchanged gates. See [the artifact identities](CURRENT_SOFTWARE_EVIDENCE.md).

An independent [formal extension workflow](FAIRGRAD_FORMAL_WORKFLOW.md) now
provides the fixed three-seed route without changing the original four-method
runner. Its completed terminal acceptance has a separate receipt from the original preparation and manual submission.
