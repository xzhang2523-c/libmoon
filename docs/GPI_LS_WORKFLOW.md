# GPI-LS for continuous MORL tasks

`libmoon.solver.morl.gpils_workflow` provides a model-free GPI-LS workflow
around MORL-Baselines 1.3.0. It uses that release's continuous-action learner
and linear-support policy selection with the seven LibMOON PG-MORL task
migrations. It is GPI-LS, not the model-based GPI-PD algorithm.

Install the optional dependencies in a suitable Python environment with
`pip install '.[morl-gpils]'`. Building `pycddlib==2.1.6` on Linux may require
the GMP development headers and a C compiler. The existing `morl` extra alone
does not install this dependency. The wheel containing this workflow has only
been tested with the development dependency profile described in the evidence;
this is not a release announcement.

```python
from libmoon.solver.morl.gpils_workflow import GPILSTraining

trainer = GPILSTraining(
    'MO-Hopper-v3', seed=0, device='cuda',
    timesteps_per_iteration=10000, selection_episodes=5,
)
try:
    # A run_iteration includes selection, training and support update. Limit
    # work by the intended interaction budget, not by a wall-clock kill timer.
    for _ in range(4):
        if trainer.run_iteration() is None:
            break
        trainer.save('gpils-boundary.pt')
    result = trainer.evaluate(episodes=2, use_gpi=True)
    print(result['ledger'], result['preferences'])
finally:
    trainer.close()

resumed = GPILSTraining.load('gpils-boundary.pt', device='cuda')
try:
    resumed.run_iteration()
    resumed.save('gpils-next-boundary.pt')
finally:
    resumed.close()
```

The checkpoint is valid after a complete iteration. It contains the actor,
critics, target networks, optimizers, replay buffer, linear-support state,
environment and random-number state, and interaction ledger. Recovery uses the
same device **type** and task contract; it is not a promise of bitwise equality
across different CPU/GPU models or library builds. An interruption during an
iteration returns to the last saved boundary. Preserve the original checkpoint
and any interrupted work when continuing an experiment.

For inference on a CPU, load the actor and critics independently of the training
device. `use_gpi=True` chooses among the saved weight support using the learned
value functions; `False` uses the conditional actor directly.

The defaults differ: `GPILSTraining.evaluate(..., use_gpi=True)` evaluates
`gpi_support` unless specified otherwise, while `GPILSPredictor.action(...,
use_gpi=False)` uses `conditional_actor` by default. Evaluation results record
both `use_gpi` and `action_mode`. Set the mode explicitly when reproducing a
reported metric. The existing Swimmer and six-path GPI-LS quality results use
`conditional_actor`; they do not report GPI-support deployment quality.

```python
from libmoon.solver.morl.gpils_workflow import GPILSPredictor

predictor = GPILSPredictor('gpils-boundary.pt', device='cpu')
try:
    observation, _ = predictor.env.reset(seed=300000)
    action = predictor.action(observation, [1/3, 1/3, 1/3], use_gpi=True)
finally:
    predictor.close()
```

`trainer.evaluate` uses deterministic actions and the same reset seeds for
each requested preference. It records final-evaluation interactions separately
from training and the sometimes substantial internal selection interactions.
It does not silently turn deterministic actions into the stochastic evaluation
used by some PPO/CAPQL experiments. The caller must choose a comparison
protocol, report all phases and account for any discarded interrupted tail.

The 1.3.0 upstream non-prioritized replay route returns an index placeholder
that its update routine does not unpack. The LibMOON adapter removes only that
unused sixth item for `per=False`; prioritized replay and the remaining learning
and support logic follow the upstream implementation. The original failure and
the CPU/A100 development comparisons are preserved with this stage's evidence.

## Evaluated environments

The [interaction table](../results/mtl/README.md#gpi-ls-interactions-summed-over-three-seeds)
includes three seeds each for MO-HalfCheetah-v2, MO-Hopper-v3, MO-Swimmer-v2
and MO-Walker2d-v2. These twelve paths complement the 63 paths of the three
other methods. The remaining three migrations have no equivalent GPI-LS
panel here. Keep training, internal selection and evaluation separate.
