# Optional GP recovery for inherited MOBO methods

`run_mobo` provides an explicit recovery policy for the Matérn 5/2 Gaussian
process used by DirHV-EGO, PSL-MOBO and PSL-DirHV-EI. The lower-level
`run_bounded` supports DirHV-EGO and `run_upstream` supports both PSL methods:

```python
from libmoon.solver.mobo.surrogate_models.precise_gp import POLICY
from libmoon.solver.mobo.unified_workflow import run_mobo

result = run_mobo(
    objective, method="dirhvego", gp_recovery_policy=POLICY,
    identity=problem_id, bounds=bounds, n_obj=n_obj, reference=reference,
    output=output_dir, seed=seed, budget=budget, batch=batch,
    initial_design=initial_design,
)
```

For either PSL method, supply its method name (`pslmobo` or `psldirhvei`)
and, optionally, its usual `solver_options`; the same `gp_recovery_policy`
argument selects this policy. It also applies on a matching Adult problem when
explicitly requested, instead of its automatically selected Adult policy.

The first fit uses the existing L-BFGS-B solver. The policy then evaluates the
projected gradient of the same likelihood at its returned parameters, including
when the solver reports success based on relative objective reduction. If the
gradient exceeds the existing `1e-5` tolerance, the fit continues using the
same kernel, parameter bounds and diagonal noise in higher precision. A local
projected step and a 44-digit decimal fallback handle harder line searches.
If the fit still cannot meet the criterion, it raises before selecting another
query rather than treating the fit as converged.

On platforms where `numpy.longdouble` has additional precision, it is used
first; otherwise the decimal implementation is used. The optional policy can
cost substantially more CPU time than the default, especially for larger or
poorly conditioned covariance matrices. It does not change the query budget,
the externally retained observations, or the default behavior when the option
is omitted. Identical deterministic observations may still be grouped using
the equivalent per-observation diagonal noise already used by `GaussianProcess`.

Each checkpoint records the policy, the native optimizer status, native and
final parameters, whether a repair was applied, and the final projected
gradient for each fit. The runtime binding includes the recovery implementation
and numerical precision. `resume_mobo` reads the saved option from the
checkpoint; it does not need the caller to supply it again. As for other
LibMOON checkpoints, a changed execution implementation is not silently treated
as an exact continuation of an earlier run.

The policy applies to this library's Matérn 5/2 kernel with its diagonal noise;
it is not a general convergence guarantee for arbitrary GP kernels. Boundary
warnings, acquisition optimizer retries and other BoTorch numerical warnings
are separate from this GP fit recovery and should be interpreted separately.
