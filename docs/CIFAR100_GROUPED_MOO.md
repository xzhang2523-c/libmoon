# CIFAR-100 grouped-objective training

`CIFAR100GroupedMOO` trains the existing shared CIFAR-100 network and twenty
known-task classification heads for two group losses. Each loss is the mean
cross-entropy of ten coarse tasks: animals and people, or plants, objects and
scenes. Each training batch contains examples from all twenty tasks.

```python
from libmoon.model.cifar100_grouped_moo import CIFAR100GroupedMOO
from libmoon.problem.mtl.loaders.cifar100_loader import CIFAR100Tasks

train = CIFAR100Tasks('/path/to/prepared/cifar20', split='train')
solver = CIFAR100GroupedMOO('ls', seed=0, preference=[0.5, 0.5],
                            device='cpu', per_task_batch=10)
metrics = solver.train_epoch(train)
solver.save_checkpoint('epoch-1.pt', context={'data': train.identity})

restored = CIFAR100GroupedMOO('ls', seed=0, preference=[0.5, 0.5],
                              device='cpu', per_task_batch=10)
restored.load_checkpoint('epoch-1.pt', expected_context={'data': train.identity})
next_metrics = restored.train_epoch(train)
```

Supported methods are `ls`, `tche`, `pmgda`, `mgda`, and `epo`. The two numbers are positive
scalarization weights for LS/Tche; EPO/PMGDA instead interpret them as an
objective-space target ray. The same numerical pair does not imply equivalent
preferences across these contracts. PMGDA acts on shared and private parameters
and checks its Adam correction on the same minibatch, backtracking or using a
core-weighted descent fallback as needed. This guard is not a guarantee that a
ray is feasible or satisfied on validation data. Save and restore at complete
epoch boundaries; checkpoints contain model, optimizer, sampling and method
state. The training loader does not read the official CIFAR-100 test split.

MGDA takes `preference=None` and produces one model per initialization. It
minimizes the norm of a convex combination of the two full-parameter group
gradients. This differs from the twenty-task shared-parameter MGDA adapter.
EPO uses the existing checked LP core, with importance weights reciprocal to
the requested objective ray. Both methods include the shared CNN and all
private heads in the Jacobian, without gradient normalization. A head has zero
derivative for the other group's objective. A zero core weight can leave its
own group's private heads unchanged on the first step; this is valid.

The resulting weighted gradient feeds the same Adam optimizer. These methods
do not claim that Adam preserves every core direction guarantee, nor that
an arbitrary ray is attainable. EPO surfaces uncertified or infeasible solves
without substituting another method. Its LP has no configured time limit.
The LP is rebuilt from current losses and gradients at each update, with no
learned or warm-start state required for the next solve. Model, Adam, counters,
sampling RNG and accumulated adapter diagnostics are saved in the checkpoint.

For an installed-wheel user, copy the matching example to a directory outside
the repository and run:

```bash
python cifar100_grouped_train.py --data /path/to/cifar20 --method mgda \
  --seed 0 --device cuda:0 --epochs 1 --output mgda-first
python cifar100_grouped_train.py --data /path/to/cifar20 --method mgda \
  --seed 0 --device cuda:0 --epochs 2 --resume mgda-first/epoch-1.pt \
  --output mgda-resumed
```

For EPO, use `--method epo --preference r1 r2` with a strictly positive,
normalized objective-space ray. Set it using training evidence before running
the comparison. The example evaluates validation only, and saves a portable
prediction bundle. Epochs are a cumulative update budget, not a wall-clock cap.

The earlier 45-model LS/Tche/PMGDA study has completed validation acceptance
and a fixed-model official-test evaluation. MGDA/EPO are a later software and
experiment extension; their unfinished runs have no performance claim. See
[the grouped study summary](CIFAR100_GROUPED_RESULTS.md).
