# Bounded EPO backend execution

## User option

`EPOSolver(..., lp_time_limit_ms=1000)` forwards a positive integer to GLPK's
native `tm_lim`, through CVXPY's nested `glpk` options. `EPOCore` and `EPO_LP`
accept the same keyword. `None` is the default and sends no new limit option.
The setting is independent of `lp_scaling` and does not change the objective,
feasible set, preferences or default solver. The limit is per LP, not per epoch
or training run; Python imports and CVXPY canonicalization are outside it.

Uncertified backend results raise an error, clear the current certificate, and
increment the failure count. No fallback weights are returned. A generic backend
error is not labeled as a confirmed timeout. This native limit is not a hard
wall-clock guarantee; use a supervised subprocess for a strict whole-call bound.

## Saved-input diagnosis (2026-10-02)

The two previously saved EPO/DTLZ4-m5/seed415 matrices were replayed in separate
processes. Each process imported its dependencies, loaded matrices and signaled
readiness before the parent released the solve. Inputs were hashed before and
after. A 5-second parent guard killed and reaped any remaining worker. Original
backend options were retained except for the explicitly named variation.

| Input reconstruction | Unscaled, no native limit | Unscaled, 1000 ms native limit | Scaled, no native limit |
| --- | --- | --- | --- |
| CPU | External guard at 5 seconds | `unknown`, 1.000 seconds | `optimal`, about 0.00015 seconds |
| CUDA | External guard at 5 seconds | `unknown`, 1.000 seconds | `optimal`, about 0.00016 seconds |

GLPK executes on CPU in all six calls; CPU/CUDA identify how the original inputs
were reconstructed. Startup took about 0.28–0.32 seconds and is excluded from
backend timings. Single-call timings diagnose this case, not library throughput.
Both scaled solutions passed the original constraint checks, with maximum
normalized residual about 2.22e-16. An `unknown` return has no certified solution.

This rules out dependency import as the sole explanation of the observed delay.
It does not recover the historical process state, identify an internal GLPK bug,
or reproduce the final error of the original hours-long run. The three original
formal failures remain unchanged. See the earlier diagnosis.

## Reproduce and inspect

Run in an environment with NumPy and CVXOPT, using a new output directory:

```bash
python research/epo_bounded_diagnosis.py --output reports/epo-bounded-local --limit 5
```

Saved receipt records input/module
hashes, status, options, startup/solve timing and original-constraint residuals.
The small matrices are already included in `docs/validation/r2-native-lp-20261002`.
The harness requires a new output directory and preserves every attempted case.

`tests/test_epo_time_limit.py` exercises native option forwarding through the
public solver with scaling on/off, default behavior, input rejection, unknown
status handling and saved-state product calls under an outer process deadline.
Different supported backend versions may solve the saved case; the regression
requires a bounded, explicit outcome rather than requiring a particular failure.

## Installed-package verification

The same wheel was checked outside the repository in baseline CPU and CUDA
environments; see installation validation for
versions, executed checks and scope.
