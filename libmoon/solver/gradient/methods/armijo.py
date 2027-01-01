"""MGDA with a feasible straight-line Armijo step for independent rows."""
import numpy as np
import torch

from libmoon.metrics import compute_hv
from libmoon.util.gradient import get_moo_Jacobian_batch, jacobian_backend_for
from .core.mgda_core import solve_mgda_batch


def solve_armijo(problem, x, *, step_size, n_epoch, tol, record_history, hv_ref,
                 jacobian_backend):
    """Minimize every objective along the unprojected MGDA direction.

    A blocked boundary step is a stall, not a constrained stationarity claim.
    Use BoxMGDA for a box-aware direction and dual certificate.
    """
    if jacobian_backend_for(problem) != "batched":
        raise ValueError("Rowwise line search requires independent_rows=True")
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("Armijo requires a positive finite initial step")

    def evaluate(points):
        y = problem.evaluate(points)
        if y.shape != (len(x), problem.n_obj) or not torch.isfinite(y).all():
            raise FloatingPointError("Invalid Armijo objectives")
        return y

    lo = torch.as_tensor(getattr(problem, "lbound", -np.inf), device=x.device, dtype=x.dtype)
    hi = torch.as_tensor(getattr(problem, "ubound", np.inf), device=x.device, dtype=x.dtype)
    history, hypervolumes, norms = [], [], []
    reason, iterations = "max_epochs", 0
    for _ in range(n_epoch):
        point = x.detach().requires_grad_()
        value = evaluate(point)
        jac = get_moo_Jacobian_batch(point, value, problem.n_obj,
                                     jacobian_backend=jacobian_backend, problem=problem)
        alpha = solve_mgda_batch(jac)
        direction = -(jac * alpha[..., None]).sum(dim=1)
        slope = (jac * direction[:, None]).sum(dim=2)
        pending = (slope < 0).all(dim=1)
        scale = x.new_full((len(x), 1), step_size)
        updated = x.clone()
        before = value.detach()
        for _ in range(41):
            if not pending.any():
                break
            trial = x + scale * direction
            valid = pending & ((trial >= lo) & (trial <= hi) & torch.isfinite(trial)).all(dim=1)
            candidate = torch.where(valid[:, None], trial, x)
            after = evaluate(candidate)
            accepted = valid & (after <= before + 1e-4 * scale * slope).all(dim=1)
            updated[accepted] = candidate[accepted]
            pending &= ~accepted
            scale *= .5
        change = float((updated - x).abs().max())
        iterations += 1
        if record_history:
            history.append(before.cpu().numpy().copy())
            hypervolumes.append(compute_hv(history[-1], ref_point=hv_ref))
            norms.append(change)
        x = updated
        if change == 0 or (tol and change <= tol):
            reason = "no_progress" if change == 0 else "step_tolerance"
            break
    return dict(x=x.cpu().numpy(), y=evaluate(x).detach().cpu().numpy(),
                n_iter=iterations, stop_reason=reason, y_history=history,
                hv_history=hypervolumes, step_norm_history=norms, history_timing="pre_update")
