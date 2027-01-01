"""Direction-preserving PMGDA steps with explicit finite-step acceptance.

This is an integration policy, not a different QP/LP or a claim of author-code
trajectory equivalence. Legacy Adam remains separately selectable. A correction
must decrease h; prediction must stay in the original band and descend each loss.
"""
import numpy as np
import torch
from pymoo.indicators.hv import HV

from libmoon.util.constant import get_hv_ref
from libmoon.util.gradient import get_moo_Jacobian_batch
from libmoon.util.ray_boundary import ray_band_state


def _face_prediction(jac, c, direction, point, lower, upper, diagnostics):
    """Restore tangency after a bound blocks part of a prediction.

    Freeze only coordinates that point out of the box. Re-solve the same
    tangent QP on the remaining columns until no new bounds are violated.
    The finite-step acceptance test always uses the full objectives.
    """
    from libmoon.solver.gradient.methods.pmgda_solver import prediction_coefficients
    while True:
        blocked = ((point <= lower) & (direction < 0)) | ((point >= upper) & (direction > 0))
        if not bool(blocked.any()):
            return direction, c @ jac
        jac = jac.masked_fill(blocked.unsqueeze(0), 0)
        alpha = prediction_coefficients(jac, c)
        direction = -(alpha[:, None] * jac).sum(0)
        diagnostics['face_predictions'] += 1


def directional_solve(solver, initial):
    from libmoon.solver.gradient.methods.pmgda_solver import constraint
    problem = solver.problem
    if (not isinstance(initial, torch.Tensor) or initial.ndim != 2 or not len(initial)
            or initial.shape[1] != problem.n_var
            or not initial.is_floating_point() or not torch.isfinite(initial).all()):
        raise ValueError('Expected finite floating decisions with shape (K, n_var), K > 0')
    pref_values = torch.as_tensor(solver.prefs)
    if (pref_values.shape != (len(initial), problem.n_obj)
            or not torch.isfinite(pref_values).all()):
        raise ValueError('preferences must have shape (K, n_obj), matching decision rows')
    solver.n_prob, solver.n_obj = len(initial), problem.n_obj
    x = initial.detach().clone().requires_grad_(True)
    prefs = torch.as_tensor(solver.prefs, dtype=x.dtype, device=x.device)
    lower = upper = None
    if hasattr(problem, 'lbound') or hasattr(problem, 'ubound'):
        if not (hasattr(problem, 'lbound') and hasattr(problem, 'ubound')):
            raise ValueError('problem must supply both lower and upper bounds')
        lower = torch.as_tensor(problem.lbound, dtype=x.dtype, device=x.device)
        upper = torch.as_tensor(problem.ubound, dtype=x.dtype, device=x.device)
        if (lower.shape not in ((), (problem.n_var,)) or upper.shape not in ((), (problem.n_var,))
                or not torch.isfinite(lower).all() or not torch.isfinite(upper).all()
                or (lower > upper).any()):
            raise ValueError('bounds must be finite ordered scalars or n_var vectors')
        if (x.detach() < lower).any() or (x.detach() > upper).any():
            raise ValueError('Initial decisions outside the problem box')
        if solver.epoch and hasattr(problem, 'gradient_lbound'):
            safe = torch.as_tensor(problem.gradient_lbound, dtype=x.dtype, device=x.device)
            if safe.shape != (problem.n_var,) or not torch.isfinite(safe).all() or (safe > upper).any():
                raise ValueError('gradient_lbound must be a finite feasible n_var vector')
            lower = torch.maximum(lower, safe)
            with torch.no_grad():
                x.clamp_(lower, upper)
    ref = (get_hv_ref(problem.problem_name, problem.n_obj) if solver.hv_ref is None
           else solver.hv_ref.copy())
    if ref.shape != (problem.n_obj,) or not np.isfinite(ref).all():
        raise ValueError('hv_ref must be a finite vector matching n_obj')
    if solver.history_timing not in ('pre_update', 'post_update'):
        raise ValueError('history_timing must be pre_update or post_update')
    indicator = HV(ref_point=ref) if solver.record_history else None
    history, hv_history, norms = [], [], []
    allow_inward = solver.update_rule != 'directional_backtracking_v1'
    diagnostics = dict(update_rule=('pmgda_directional_backtracking.v2' if allow_inward
                                    else 'pmgda_directional_backtracking.v1'),
                       accepted_steps=0, rejected_trials=0, stalled_steps=0,
                       zero_displacements=0, face_predictions=0,
                       normalized=solver.normalize_direction, inward_fallback_steps=0, objective_value_calls=0, max_backtracks=40, armijo=1e-4)
    stop = 'max_epochs'
    for iteration in range(solver.epoch):
        values = solver._evaluate_objectives(problem, x, 'before directional update')
        diagnostics['objective_value_calls'] += 1
        if solver.record_history and solver.history_timing == 'pre_update':
            history.append(values.detach().cpu().numpy().copy())
            hv_history.append(indicator.do(history[-1]))
        jac = get_moo_Jacobian_batch(x, values, solver.n_obj, problem=problem,
                                     jacobian_backend=solver.jacobian_backend)
        before = x.detach().clone()
        for index in range(len(x)):
            f = values[index].detach()
            fv = f.clone().requires_grad_(True)
            h = constraint(fv, prefs[index]).sum()
            c = torch.autograd.grad(h, fv)[0].detach()
            h0, in_band, _ = ray_band_state(f, prefs[index], solver.h_tol, float(h.detach()))
            alpha = solver.pmgda_core.get_alpha(jac[index], f, index)
            direction = -(alpha[:, None] * jac[index]).sum(0).detach()
            grad_h = c @ jac[index]
            if allow_inward and lower is not None:
                if in_band:
                    direction, grad_h = _face_prediction(
                        jac[index], c, direction, before[index], lower, upper, diagnostics)
                else:
                    blocked = ((before[index] <= lower) & (direction < 0)) | (
                        (before[index] >= upper) & (direction > 0))
                    direction = direction.masked_fill(blocked, 0)
                    if float(grad_h @ direction) >= 0:
                        # Removing blocked components can erase LP descent.
                        direction = -grad_h
                        blocked = ((before[index] <= lower) & (direction < 0)) | (
                            (before[index] >= upper) & (direction > 0))
                        direction = direction.masked_fill(blocked, 0)
            if solver.normalize_direction:
                length = torch.linalg.vector_norm(direction)
                if length > 0:
                    direction = direction / length
            accepted = False
            rate = solver.step_size
            for _ in range(41):
                trial = before[index] + rate * direction
                if lower is not None:
                    trial = trial.clamp(lower, upper)
                # Further halving cannot move a box-projected point that
                # already rounds back to the same representable decision.
                if torch.equal(trial, before[index]):
                    diagnostics['zero_displacements'] += 1
                    diagnostics['rejected_trials'] += 1
                    break
                delta = trial - before[index]
                with torch.no_grad():
                    trial_values = solver._evaluate_objectives(
                        problem, trial[None], 'at directional trial', expected_rows=1,
                        check_finite=False)[0]
                    diagnostics['objective_value_calls'] += 1
                    trial_h = (float(constraint(trial_values, prefs[index]).sum())
                               if torch.isfinite(trial_values).all() else float('inf'))
                    trial_in_band = False
                    if np.isfinite(trial_h):
                        trial_h, trial_in_band, _ = ray_band_state(trial_values, prefs[index], solver.h_tol, trial_h)
                finite = torch.isfinite(trial_values).all() and np.isfinite(trial_h)
                if not in_band:
                    slope = float(grad_h @ delta)
                    okay = finite and slope < 0 and trial_h < h0 and trial_h <= h0 + 1e-4 * slope
                else:
                    # Only roundoff in objective arithmetic is allowed; the
                    # native h gate itself is never widened.
                    roundoff = 32 * torch.finfo(x.dtype).eps * f.abs().clamp_min(1)
                    okay = (finite and trial_in_band
                            and bool((trial_values <= f + 1e-4 * (jac[index] @ delta) + roundoff).all()))
                if okay:
                    with torch.no_grad():
                        x[index].copy_(trial)
                    diagnostics['accepted_steps'] += 1
                    accepted = True
                    break
                diagnostics['rejected_trials'] += 1
                rate *= .5
            if not accepted and allow_inward and in_band:
                # At the edge of a curved ray band, an exactly tangent common
                # descent can leave the band at every nonzero finite step. Mix
                # it with an inward preference gradient and retain the original
                # objective and strict band checks on the actual trial.
                direction_norm = torch.linalg.vector_norm(direction)
                preference_norm = torch.linalg.vector_norm(grad_h)
                if direction_norm > 0 and preference_norm > 0:
                    for fraction in (.1, .03, .01, .003, .001, .0001):
                        candidate_direction = direction - fraction * direction_norm / preference_norm * grad_h
                        if not bool((jac[index] @ candidate_direction <= 0).all()):
                            continue
                        rate = solver.step_size
                        for _ in range(41):
                            trial = before[index] + rate * candidate_direction
                            if lower is not None:
                                trial = trial.clamp(lower, upper)
                            if torch.equal(trial, before[index]):
                                diagnostics['zero_displacements'] += 1
                                diagnostics['rejected_trials'] += 1
                                break
                            delta = trial - before[index]
                            if not bool((jac[index] @ delta <= 0).all()):
                                rate *= .5
                                continue
                            with torch.no_grad():
                                trial_values = solver._evaluate_objectives(
                                    problem, trial[None], 'at inward directional trial', expected_rows=1,
                                    check_finite=False)[0]
                                diagnostics['objective_value_calls'] += 1
                                trial_h = (float(constraint(trial_values, prefs[index]).sum())
                                           if torch.isfinite(trial_values).all() else float('inf'))
                                trial_in_band = False
                                if np.isfinite(trial_h):
                                    trial_h, trial_in_band, _ = ray_band_state(
                                        trial_values, prefs[index], solver.h_tol, trial_h)
                            roundoff = 32 * torch.finfo(x.dtype).eps * f.abs().clamp_min(1)
                            if (torch.isfinite(trial_values).all() and trial_in_band
                                    and bool((trial_values <= f + 1e-4 * (jac[index] @ delta) + roundoff).all())):
                                with torch.no_grad():
                                    x[index].copy_(trial)
                                diagnostics['accepted_steps'] += 1
                                diagnostics['inward_fallback_steps'] += 1
                                accepted = True
                                break
                            diagnostics['rejected_trials'] += 1
                            rate *= .5
                        if accepted:
                            break
            if not accepted:
                diagnostics['stalled_steps'] += 1
        norm = float((x.detach() - before).abs().max())
        if solver.record_history:
            norms.append(norm)
            if solver.history_timing == 'post_update':
                with torch.no_grad():
                    recorded = solver._evaluate_objectives(problem, x, 'after directional update')
                diagnostics['objective_value_calls'] += 1
                history.append(recorded.detach().cpu().numpy().copy())
                hv_history.append(indicator.do(history[-1]))
        if solver.tol is not None and solver.tol > 0 and norm <= solver.tol:
            with torch.no_grad():
                stopped_values = solver._evaluate_objectives(problem, x, 'at directional stopping check')
                diagnostics['objective_value_calls'] += 1
                final_band = [ray_band_state(v, p, solver.h_tol, float(constraint(v, p).sum()))[1]
                              for v, p in zip(stopped_values, prefs)]
            if all(final_band):
                stop = 'step_tolerance_and_preference'
                break
    with torch.no_grad():
        y = solver._evaluate_objectives(problem, x, 'at final directional state')
        diagnostics['objective_value_calls'] += 1
        band = [ray_band_state(v, p, solver.h_tol, float(constraint(v, p).sum())) for v, p in zip(y, prefs)]
        h = [value[0] for value in band]
    return dict(x=x.detach().cpu().numpy().copy(), y=y.detach().cpu().numpy().copy(),
                n_iter=iteration+1 if solver.epoch else 0, stop_reason=stop,
                hv_history=hv_history, y_history=history, step_norm_history=norms,
                hv_ref=np.asarray(ref), record_history=solver.record_history,
                history_timing=solver.history_timing, update_rule=diagnostics['update_rule'],
                preference_satisfied=[value[1] for value in band],
                final_preference_distance=h, step_diagnostics=diagnostics)
