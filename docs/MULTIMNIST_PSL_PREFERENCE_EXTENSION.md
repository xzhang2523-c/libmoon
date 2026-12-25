# Conditional-image PSL extension

`MultiMNISTPreferencePSL` in `libmoon.solver.psl.multimnist_preference_workflow`
adds HV2, EPO and PMGDA to the existing generated-classifier image workflow.
It uses the same public dataset and checkpoint interfaces as
[`MultiMNISTPSL`](MULTIMNIST_CONDITIONAL_PSL.md):

```python
from libmoon.problem.mtl.loaders.multimnist_loader import MultiMNISTData
from libmoon.solver.psl.multimnist_preference_workflow import MultiMNISTPreferencePSL

rows = MultiMNISTData('mnist', 'train', root='/data/author-multimnist.npz')
context = {'data_split': 'my-fixed-training-split'}
trainer = MultiMNISTPreferencePSL('epo', 0, device='cpu', batch_size=16)
facts = trainer.train_dataset_step(rows)
trainer.save('/results/image-epo.pt', context=context)

continued = MultiMNISTPreferencePSL.load(
    '/results/image-epo.pt', device='cpu', expected_context=context)
next_facts = continued.train_dataset_step(rows)
predictor = MultiMNISTPreferencePSL.load(
    '/results/image-epo.pt', device='cpu', inference_only=True)
left_logits, right_logits = predictor.logits(rows.X[:8], [.3, .7])
```

Use `method='hv2'` or `method='pmgda'` for the other adapters. The example
demonstrates one update and continuation, not a recommended training budget.
The loader preserves author pixels; the workflow scales them by 1/255 once.

HV2 uses the [locked HVPSL author implementation](https://github.com/xzhang2523/hvpsl/blob/3b7a2bf8e6e51c922ed6255ddf3f58f8511118bb/hvpsl/psl_main.py):
the mean of the maximum powered objective gap divided by the powered angular
direction. Directions use the existing author's componentwise clipping and
are not renormalized. For cross entropy, zero is a valid componentwise lower
bound. Tied maximum components share the gradient, matching `torch.max(vector)`.
The inherited HyperNet, classifier, Adam and image budget are a common-backbone
adaptation; this does not reproduce the author's network or reported results.

EPO and PMGDA reuse the existing checked cores, including their original
thresholds and failure policy. A condition is a target loss ray. EPO passes
its reciprocal to its existing importance-weight core. The core Jacobian is
taken with respect to all generated classifier parameters, including both
generated private heads. An unused head has a zero derivative for that task.
The detached coefficients weight the task-loss sum, which is differentiated
through all HyperNet parameters. There is no independently optimized target
network. This decision-space contract differs from a shared-parameter-only
MTL adapter and from independent fixed-preference task models.

Each sampled condition creates a fresh numerical core, so no implicit LP/QP
warm state crosses updates. Checkpoints include the model, Adam, condition
sampler, data permutation and cursor, numerical RNGs, counters and method
diagnostics. Same-device continuation checks a real subsequent update and
the complete state. CPU reload is inference only. Failed updates require
restoring a committed checkpoint; no method fallback is substituted.

New checkpoints use `libmoon.multimnist_preference_psl.v2` and the
[image recovery contract](MULTIMNIST_CONDITIONAL_PSL.md). The recorded effective
EPO options include entropy epsilon, LP scaling and the absent time limit.
PMGDA records `h_eps`, `sigma` and LP scaling; each fresh core receives these
frozen PMGDA values explicitly. The original values and numerical certificates
are retained. Training load rejects a changed core/profile/source contract.
Old v1 states support inference in this reader and retain their original
reader for historical training continuation.

The image application uses seeds 0/1/2, a fixed 108000/12000 training-side
split, paired initial banks and data order, batch 128 and 20 epochs (16880
updates per model). Validation uses 41 conditions without official test data.
HV1 reference-gap directions, HV2 ideal-gap directions and EPO/PMGDA loss rays
have different meanings; they must not be interpreted as identical LS utility
weights. Workflow and recovery checks do not establish preference tracking or
Pareto-set quality.

## Same-batch correction guard

The optional `MultiMNISTGuardedPreferencePSL` keeps the generated-classifier
coefficient contract but checks the actual transported Adam proposal. During a
PMGDA correction step or EPO balance step it checks the proposed parameter
displacement against the respective original correction metric on the same
unchanged minibatch. It can shorten the proposal. If the Adam proposal cannot
decrease the metric, the v2 variant tries a direct step along the same
core-weighted loss gradient; it does not compute a new objective or replace the
core coefficients. Adam moments retain the proposal's optimizer update even
when the accepted parameter displacement is scaled or uses the direct gradient.
The original thresholds and core are unchanged. Other branches use the original
proposal. This is an explicitly
named execution variant, not an author-default reproduction or a guarantee on
other batches, final preference satisfaction, or Pareto optimality.

```python
from libmoon.problem.mtl.loaders.multimnist_loader import MultiMNISTData
from libmoon.solver.psl.multimnist_guarded_preference_workflow import MultiMNISTGuardedPreferencePSL

rows = MultiMNISTData('mnist', 'train', root='/data/author-multimnist.npz')
context = {'data_split': 'my-fixed-training-split'}
trainer = MultiMNISTGuardedPreferencePSL('pmgda', 0, device='cpu', batch_size=16)
result = trainer.train_dataset_step(rows)
print(result['guard'])
trainer.save('/results/guarded-image.pt', context=context)
continued = MultiMNISTGuardedPreferencePSL.load(
    '/results/guarded-image.pt', device='cpu', expected_context=context)
```

The guard supports one condition per update. It records direct-gradient
fallbacks, the extra core call, task and correction gradients, and batch
forwards in `guard` and `guard_statistics`. If the weighted gradient is not a
descent direction or all finite trials are rejected, it restores the parameter,
optimizer, sampler and counters, then requires recovery from a committed checkpoint. Guarded
checkpoints identify this variant and check its execution source for training
continuation. Historical unguarded checkpoints and results are unchanged; use
their original reader. The current source addition must be included in a new
candidate wheel before it can be used from an installation outside the checkout.

Local finite qualification used Windows PyTorch 2.6.0+cu124 with cuDNN disabled
after a retained cuDNN inference discrepancy. All three complete-state recovery
checks and CPU inference probes passed without changing `rtol=atol=1e-5`.
PyTorch 2.7.1+cu128 execution is experimental relative to the public package's
declared range. A successful load on a supported CPU profile does not certify
future training equivalence with that profile. Historical exact-count
discrepancies remain part of the scientific record; packaging and recovery
validation do not change their status. The public dependency range is unchanged.
