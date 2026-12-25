# Optional solver histories

`GradAggSolver` (LS/Tche), `MGDAUBSolver`, `EPOSolver`, `PMGDASolver` and
`GradientCallbackSolver` accept the keyword `record_history=False`. Their default
is `True`, preserving the existing pre-update histories and numerical behavior.
The five native methods also accept an explicit `hv_ref`; the callback solver
already requires one. The reference remains validated and returned in both modes.

```python
solver = GradAggSolver(
    problem, prefs, agg_name='Tche', n_epoch=1000, step_size=.01, tol=None,
    hv_ref=[1.1, 1.1], record_history=False,
)
result = solver.solve(initial_x)
```

| Result / work | `True` (default) | `False` |
| --- | --- | --- |
| `x`, `y` | Matching final decisions/objectives | Same final contract |
| `y_history` | One host NumPy observation per update, before that update | Empty list |
| `hv_history` | HV of each pre-update objective observation | Empty list; optional HV indicator not constructed |
| `step_norm_history` | Maximum absolute projected decision change per update | Empty list |
| `n_iter`, `stop_reason` | Actual updates and stopping condition | Same; count independent of list length |
| `hv_ref` | Named default or explicit reference | Same reference |
| `record_history` | `True` | `False` |

Empty histories mean recording was disabled, not zero updates or zero HV. Callers
must use `n_iter` and `stop_reason` to interpret completion. The final objective
evaluation is retained, including after early stopping. A positive `tol` still
checks projected step stagnation; `None`/zero still requests a fixed update budget.

Disabling histories avoids the optional per-update objective-to-CPU copy, HV
calculation, and accumulation of the three lists. It does **not** remove numerical
checks or all synchronization: the step norm is still checked for nonfinite updates
on every step. EPO/PMGDA and other algorithms may need CPU/LP/QP operations;
final x/y still become NumPy arrays. This switch is not a new optimization method
or evidence of a speedup. PMTL/UMOD use host objectives internally, so the common
loop retains that method-required copy; their public APIs are outside this change.

## Verified behavior

Tests independently observe every objective call, including the final evaluation,
and compare both decisions and objectives exactly on the same device. LS, Tche,
MGDA, EPO and PMGDA are checked on CPU/CUDA in float64 with fixed budgets and early
stopping. Callback inputs and outputs are also checked on CPU/CUDA in float32 and
float64. Tests reject accidental HV construction when recording is disabled,
verify scalarization only converts final x/y to NumPy, and preserve nonfinite
update errors. These checks do not assert bitwise identity across CPU and CUDA.

The installed-package workflow checks all five methods:

```powershell
python examples/recording_modes.py --device cuda --output recording-modes.npz
```

It saves both modes' final arrays and metadata after checking equality. It does
not measure runtime, so ordering and warmup cannot be mistaken for a benchmark.
`scripts/validate_distribution.py` runs it outside the checkout alongside existing
workflows. The original development benchmark continues to use full histories.

## What remains for formal timing

This supplies the optional-recording path in the [evaluation design](EVALUATION_PROTOCOL.md).
Separate audit counters, subprocess isolation, warmup, synchronized wall time,
allocated/reserved memory, sampled RSS and external adapters still need the formal
runner. Its timing mode must not install the test trajectory observer. Freeze the
updated source/wheel before any formal evaluation; the protocol's round-13 design
snapshot remains a historical design anchor rather than the new execution version.
