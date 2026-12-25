# CIFAR-100 conditioned HV2 building blocks

`CIFAR100ConditionalHV2` adds a direction-dependent affine transform to the
shared features of the existing twenty-task, five-class CIFAR-100 network.
This is an image-task adaptation of HV2, not the original author's decision
network. Each task retains its own private output head.

The condition has two positive components and describes an **objective-gap
direction from the ideal**. It is not a pair of linear scalarization weights.
`conditional_hv2_update` uses the same direction in the model and in the HV2
radial objective. A smaller direction component gives that loss a larger
penalty at the same loss value. A desired direction need not intersect the
attainable Pareto front, and a local penalty does not guarantee monotonic
held-out improvement.
Directions are passed through unchanged: the update neither normalizes nor
clips user inputs. Use the same angular-coordinate convention for training and
inference; a positive simplex vector is not silently converted to a unit ray.

The update uses the mean task cross entropy for each of the existing disjoint
ten-task groups. Every update batch must contain all twenty task IDs. Rows may
be unordered and tasks may have different counts; ordered balanced batches use
the established CIFAR reduction. The caller supplies actual sampled positive
directions and a componentwise ideal.

```python
import torch
from libmoon.model.cifar100_conditional_hv2 import (
    CIFAR100ConditionalHV2, conditional_hv2_update,
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CIFAR100ConditionalHV2().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# images, task_ids and targets come from the CIFAR training loader;
# directions is K x 2 and contains positive objective-gap directions.
event = conditional_hv2_update(model, optimizer, images, task_ids, targets, directions)
```

The default `clip_norm=4.0` applies global L2 gradient clipping, matching the
author repository's `hv2` update setting. `clip_norm=None` explicitly selects
the un-clipped update used by the earlier CIFAR development trajectories; the
upstream repository also exposes a separate `hv2noclip` setting. Sampling
distribution, optimizer and learning rate remain explicit caller choices.
For example, restricting both direction components to at least 0.10 is a
different sampling configuration from the author sampler's 0.01–0.99 clipping.

`conditional_hv2_update` performs one optimizer update; it does not own data
loading, batching, validation, random-state persistence or checkpoints. A
resumable caller must save and restore the model, optimizer, update count,
batch/augmentation/direction random states and the actual clipping and sampling
configuration together. Do not silently resume an old un-clipped trajectory
with the clipped setting and call it the same execution.

The author objective and clipping behavior are recorded in the
[fixed source revision](https://github.com/xzhang2523/hvpsl/blob/3b7a2bf8e6e51c922ed6255ddf3f58f8511118bb/hvpsl/psl_main.py).
