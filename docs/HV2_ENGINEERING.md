# Generic HV2 Pareto-set learning

`HV2PSLWorkflow` trains a direction-conditioned decision model for a supplied
differentiable problem with two or three minimization objectives. It reuses the
existing author HV2 loss, angular sampler and inherited four-layer, 256-wide PSL
model. It supports CPU/CUDA updates, full Adam/sampling recovery and CPU inference.

```python
from libmoon.solver.psl.hv2_workflow import HV2PSLWorkflow

# problem: n_var, n_obj, lbound, ubound, evaluate(N x D Tensor) -> N x M Tensor
options = dict(identity="my-engineering-problem.scaled.v1", ideal=[0., 0.],
               seed=0, batch_size=128, learning_rate=.001)
learner = HV2PSLWorkflow(problem, device="cuda:0", **options)
for _ in range(3000):
    learner.step()
learner.save("hv2.pt")

continued = HV2PSLWorkflow(problem, device="cuda:0", **options)
continued.load("hv2.pt")
predictor = HV2PSLWorkflow(problem, device="cpu", **options).load_for_inference("hv2.pt")
decisions = predictor.generate([[.6, .8]])
```

For `m` objectives the mean loss is
`max_i ((f_i(x)-ideal_i)**m / direction_i**m)`, matching the
[locked author's HV2 implementation](https://github.com/xzhang2523/hvpsl/blob/3b7a2bf8e6e51c922ed6255ddf3f58f8511118bb/hvpsl/psl_main.py).
Equal maxima share their subgradient. Positive angular ideal-gap directions
differ from LS utility weights, EPO/PMGDA objective rays and HV1 reference-gap
directions. The sampler clips components to [.01,.99] without renormalization.

The supplied ideal is fixed in the objective coordinates. Observations below
it raise an error and preserve the failing values; they are not shifted after
observation. Use one ideal entry per objective. The two-objective example above
extends to three objectives by supplying a three-entry ideal and directions.
Near a fixed ideal, the supplied objective should use stable equivalent
arithmetic. A negative value caused by FP32 cancellation is still surfaced;
the workflow does not move the ideal or clip that observation to zero.

The common-backbone adaptation retains Adam and gradient clipping at norm one,
as the other LibMOON conditional workflows do. These network/optimizer settings
and the NumPy random stream are distinct from the author's full experiment.
The tensor loss is reused from the existing image-HV2 adapter without changing
that adapter or its historical source-bound training checkpoints.

Recovery checks the problem, ideal, dimensions, bounds, sampler, numerical
runtime and device. CPU inference restores predictor weights and prevents further
updates. Evaluate saved decisions independently and report objective calls and
condition response as well as set HV.

The exact rounded RE35 value interface is described in
[VALUE_ONLY_EA.md](VALUE_ONLY_EA.md); it is not silently relaxed for this workflow.

For cross-profile initialization, finite-set reverse-mode cost units and the
historical PMTL precision boundary, see
[engineering comparison contracts](ENGINEERING_COMPARISON_CONTRACTS.md).
