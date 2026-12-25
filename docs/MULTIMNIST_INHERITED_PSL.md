# COSMOS and PBI on the MultiMNIST conditional model

`MultiMNISTInheritedPSL` extends the existing HyperNet/LeNetTarget image
workflow with the library's inherited COSMOS and PBI scalarizations. The
two-element positive simplex input identifies a **loss-space direction**;
it should not be silently equated with an LS utility weight or an HVPSL
angular condition. This is an adaptation of existing library rules to the
common image backbone, not a claim to reproduce author-default training.

The effective inherited choices are COSMOS coefficient 8 and PBI coefficient
1, both with ideal/reference offset 0. The COSMOS rule rejects a zero loss
vector because its direction is undefined; it does not change or clip the
underlying scalarization. The existing image normalization, optimizer,
sampling, batching, checkpoint and CPU inference interface are retained.

```python
from libmoon.solver.psl.multimnist_inherited_workflow import MultiMNISTInheritedPSL

trainer = MultiMNISTInheritedPSL('cosmos', seed=0, device='cpu', batch_size=128)
# image_batch: N x 1 x 36 x 36 uint8; labels: N x 2 integer digit labels
trainer.train_batch(image_batch, labels)
trainer.save('image-psl.pt', context={'dataset': 'my-training-data'})
predictor = MultiMNISTInheritedPSL.load('image-psl.pt', device='cpu',
                                       inference_only=True,
                                       expected_context={'dataset': 'my-training-data'})
left_logits, right_logits = predictor.logits(image_batch, [.3, .7])
```

`pbi` is the other supported method. Training checkpoints bind model,
optimizer, random generators, partial-epoch permutation and the adapter source;
training continuation requires its saved execution profile. The existing LS,
Tche, HV1, HV2, EPO and PMGDA workflows and historical checkpoints are not
rewritten by this extension. Scientific results are reported separately from
this software interface.
