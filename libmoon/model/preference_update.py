"""Actual finite parameter steps for stochastic PMGDA integration.

The acceptance condition concerns the current, unchanged minibatch. It does
not imply improvement on another minibatch or on an independent evaluation
set. Core coefficients and task gradients are never clipped or normalized.
"""
import math

import torch

from libmoon.solver.gradient.methods.pmgda_solver import constraint


def pmgda_parameter_step(model, jacobian, losses, ray, evaluate_losses, *,
                         learning_rate, h_tol, max_backtracks=40):
    """Apply the transported raw gradient with explicit same-batch acceptance.

    ``parameter.grad`` contains the combined descent gradient, including all
    private heads. Trials change parameters only, with no Adam momentum or
    optimizer state transitions. An exhausted search restores all parameters
    and raises; it is never counted as an accepted update.
    """
    if (not math.isfinite(learning_rate) or learning_rate <= 0 or
            not math.isfinite(h_tol) or h_tol < 0):
        raise ValueError('Positive finite learning rate and nonnegative finite h tolerance required')
    if type(max_backtracks) is not int or max_backtracks < 0:
        raise ValueError('max_backtracks must be a nonnegative integer')
    parameters = list(model.parameters())
    before = [p.detach().clone() for p in parameters]
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
        raise ValueError('Transport a finite combined gradient before applying the step')
    jac = jacobian.detach().to(device='cpu', dtype=torch.float64)
    old = losses.detach().to(device='cpu', dtype=torch.float64)
    pref = torch.as_tensor(ray, dtype=torch.float64, device='cpu')
    if jac.shape != (len(old), sum(p.numel() for p in parameters)) or not torch.isfinite(jac).all():
        raise ValueError('Jacobian does not cover all model parameters')
    values = old.clone().requires_grad_(True)
    h = constraint(values, pref).sum()
    loss_derivative = torch.autograd.grad(h, values)[0].detach()
    h0 = float(h.detach())
    correction = h0 > h_tol
    armijo = 1e-4
    rate = learning_rate
    evaluated = 0
    try:
        for trial_index in range(max_backtracks + 1):
            with torch.no_grad():
                for p, initial in zip(parameters, before):
                    p.copy_(initial - rate * p.grad)
                delta = torch.cat([(p.detach().double() - initial.double()).reshape(-1).cpu()
                                   for p, initial in zip(parameters, before)])
                actual = evaluate_losses().detach().to(device='cpu', dtype=torch.float64)
                evaluated += 1
            trial_h = float(constraint(actual, pref).sum())
            projected = jac @ delta
            slope = float(loss_derivative @ projected)
            finite = bool(torch.isfinite(actual).all()) and math.isfinite(trial_h)
            moved = bool((delta != 0).any())
            if correction:
                accepted = finite and moved and slope < 0 and trial_h <= h0 + armijo * slope
            else:
                # Only caller-dtype evaluation roundoff; the h band is unchanged.
                roundoff = 32 * torch.finfo(parameters[0].dtype).eps * old.abs().clamp_min(1)
                accepted = (finite and moved and trial_h <= h_tol and
                            bool((actual <= old + armijo * projected + roundoff).all()))
            if accepted:
                return dict(step_policy='pmgda_same_batch_directional_backtracking.v1',
                            accepted=True, trial_evaluations=evaluated, backtracks=trial_index,
                            accepted_learning_rate=rate, same_batch_h_before=h0,
                            same_batch_h_after=trial_h, same_batch_losses_after=actual.tolist(),
                            actual_h_directional_product=slope,
                            actual_parameter_delta_norm=float(torch.linalg.vector_norm(delta)),
                            acceptance_branch='correction' if correction else 'prediction',
                            criterion_scope='current unchanged minibatch only')
            rate *= .5
    except BaseException:
        with torch.no_grad():
            for p, initial in zip(parameters, before):
                p.copy_(initial)
        raise
    with torch.no_grad():
        for p, initial in zip(parameters, before):
            p.copy_(initial)
    raise FloatingPointError(
        f'PMGDA finite parameter step rejected all {evaluated} trials; '
        f'parameters restored, h={h0}, branch={"correction" if correction else "prediction"}')
