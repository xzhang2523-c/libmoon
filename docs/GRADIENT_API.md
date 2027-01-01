# Gradient API

Install from a matching checkout with `python -m pip install .`. For EPO,
PMGDA, MGDA with three or more objectives, FERERO or Nash-MTL, use
`python -m pip install ".[solvers]"`. The development extra includes the
solver stack. Install `.[plots]` for Seaborn examples. Matplotlib remains
part of the base environment through existing plotting and pymoo paths.

## Find decisions

```python
import libmoon as lm

problem = lm.problem("ZDT1", n_var=30)
result = lm.minimize(problem, method="MGDA", n_solutions=32, steps=100,
                     seed=42, device="cpu", hv_ref=[1.2, 10.])
print(result.metrics())
ax = result.plot()
```

`lm.problem` and `libmoon.problem.synthetic` share the existing problem namespace.
Custom problems implement the `Problem` protocol with `n_var`, `n_obj`,
`problem_name` and `evaluate(x)`. This entry accepts smooth deterministic
unconstrained problems or finite boxes. Supply `x_init` for an unbounded
problem. The shape is K × D. The objective matrix has K rows and M columns.
Choose `torch.float32` or `torch.float64`. The default is float64 on CPU.
A private generator supplies the initial sample and any random preferences.
A seed does not reset a custom method's own random state.

| Method | Preference kind | Update |
| --- | --- | --- |
| `LS`, `Tche` or `TCH`, `STche` or `STCH` | `scalarization_weight` | Adam on summed scalarizations |
| `MGDA` or `MGDA-Adam` | `none` | Adam on full decision MGDA |
| `MGDA-Armijo` | `none` | Independent line search on each full MGDA direction |
| `BoxMGDA` | `none` | Box-aware two-objective direction and line search |
| `EPO` | `objective_ray` | Balance/dominance LP then Adam |
| `PMGDA` | `objective_ray` | Directional prediction/correction with backtracking |

Use `lm.Preference([[.2, .8], [.8, .2]], "objective_ray")` or a K × M array as
`preferences`. The first form catches mismatched meanings. Ray entries must
be positive. For K = 1 the default is the centroid. For two objectives the
first component is evenly spaced from 0.05 to 0.95. For more objectives
the default is a seeded simplex sample. Supply the same explicit preferences
and starts for comparisons. For EPO, use strictly positive objectives.
The output of `metrics()` includes HV against the fixed reference. Pass a
reference covering the range of interest, since points outside it contribute
zero. Only objective-ray methods report ray errors. They require nonnegative,
nonzero objective rows. `plot(objectives=(0, 1))` shows a chosen projection.

Use `termination=lm.Termination(steps=100, tol=None)` instead of the two
individual arguments. The default budget is 500 steps. BoxMGDA uses its
native stationarity criterion. A stalled step need not indicate stationarity.
The native final arrays remain available as `result["x"]` and `result["y"]`.
Set `record_history=False` to omit histories from the returned result.
BoxMGDA still computes its native trajectory. `lm.Recorder.save(result, path)`
creates a new JSON file. `lm.Recorder.load(path)` restores numerical records.
Use `x_init=previous.x` for a warm start. This does not restore Adam moments.
For exact restarts use the relevant workflow's checkpoint API.
`lm.Benchmark` exposes the existing `libmoon.benchmark` module, including
`default_config`, `run_benchmark` and `verify_benchmark`. Its diagnostic
protocol and supported methods have not changed.

## Choose the Jacobian backend

`auto` uses one reverse pass per objective for concrete ZDT1–4, ZDT6,
VLMOP1–2 and DTLZ1–7 problems. All other classes use `exact_diagonal` unless
they declare `independent_rows = True` in their own class definition.
Opt in only when changing decision row j never changes objective row i for
i different from j. Batch statistics, interactions and population penalties
can violate this condition. Subclasses must renew the declaration.

- `exact_diagonal` differentiates each scalar against the full decision matrix
  and selects its own row. The low-level three-argument call still uses this.
- `batched` differentiates the sum of each objective column on the existing
  graph. It requires independent rows.
- `torch_func` applies `vmap(jacrev(single_row))` and repeats the forward.
  It requires a pure, deterministic, independent, transform-compatible evaluator.

Use `jacobian_backend` on `minimize` or `MGDASolver`. Direct scalarizations
use their own vector-Jacobian product. For the low-level helper pass the
same `problem` that produced the objective tensor. Run the following from a
checkout with the corresponding installed wheel.

```bash
python -I scripts/benchmark_gradients.py --device cpu --output cpu.json
python -I scripts/benchmark_gradients.py --device cuda --output cuda.json
```

The report measures Jacobian construction only. It records a median across
15 measurements after four warmups, rows per second, maximum error and
peak additional allocated tensor bytes on CUDA. CUDA timing synchronizes
the device. CI checks numerical agreement and operation counts. Compare
timings on like hardware and software. A CPU run leaves CUDA memory blank.

## Train with an existing optimizer

```python
import torch
import libmoon as lm

model = torch.nn.Linear(3, 2)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
optimizer.zero_grad(set_to_none=True)
out = model(torch.ones(8, 3))
losses = [out[:, 0].square().mean(), (1 - out[:, 1]).square().mean()]
alpha = lm.backward(losses, parameters=model.parameters(), method="MGDA")
optimizer.step()
```

`lm.Optimizer` is PyTorch's optimizer base class. `backward` accepts dense
floating trainable leaves on one device and returns detached objective
weights. It adds to existing gradients. Unused parameters keep their previous
gradients. `method="LS"` accepts optional fixed nonnegative `weights`.
`MGDA` uses all selected parameters. For `MGDAUB` pass the actual shared
`representation` from this forward, upstream of all losses. That choice
only changes where the weights are estimated. The final weighted product
covers every selected parameter, including any heads you pass.

The streamed implementation recomputes pairs on the existing graph,
trading up to M(M+1)/2 task-gradient evaluations for at most two task
gradient tuples at a time. There is one final weighted product. No extra
model forward is needed. Avoid side effects in backward hooks. This
first-order interface makes no distributed, sparse or higher-order guarantee.

## Add a method

```python
import libmoon as lm

@lm.register_method("MeanGradient")
class MeanGradient(lm.GradientMethod):
    def aggregate(self, jacobian, losses, preferences):
        return jacobian.mean(dim=1)

out = lm.minimize(lm.problem("VLMOP2"), "MeanGradient", steps=10)
```

Register a zero-argument class once per process. The class may declare
`preference_type` as `none`, `scalarization_weight` or `objective_ray`.
The callback receives detached snapshots with shapes K × M × D, K × M
and K × M. Return a finite gradient tensor of shape K × D on the same
device and dtype. Adam subtracts this gradient before box projection.
Registration never replaces an existing name or changes the fixed benchmark
protocol. See [method evidence](GRADIENT_EVIDENCE.md) and [contribution
guidance](../CONTRIBUTING.md).
