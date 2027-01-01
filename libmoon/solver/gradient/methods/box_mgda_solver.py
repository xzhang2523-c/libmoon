"""Two-objective box-constrained steepest descent with componentwise Armijo.

This opt-in solver is distinct from MGDAUBSolver's Adam-and-clamp convention.
Particles must be independent, deterministic, differentiable objective problems.
"""
import math
import numpy as np
import torch

from libmoon.util.gradient import get_moo_Jacobian_batch


def _validate_box_inputs(jacobian, x, lower, upper):
    """Validate the shared domain without solving an unrelated optimization problem."""
    if (not isinstance(jacobian, torch.Tensor) or jacobian.ndim != 3
            or jacobian.shape[1] != 2 or jacobian.shape[0] == 0 or jacobian.shape[2] == 0
            or jacobian.dtype not in (torch.float32, torch.float64)):
        raise ValueError('Expected a nonempty float32/float64 Jacobian (particles, 2, variables)')
    if not isinstance(x, torch.Tensor) or x.shape != jacobian.shape[::2] or x.device != jacobian.device or x.dtype != jacobian.dtype:
        raise ValueError('x must match Jacobian shape, dtype and device')
    lower = torch.as_tensor(lower, dtype=x.dtype, device=x.device)
    upper = torch.as_tensor(upper, dtype=x.dtype, device=x.device)
    if lower.shape != (x.shape[1],) or upper.shape != lower.shape:
        raise ValueError('Bounds must have one entry per variable')
    if not all(bool(torch.isfinite(t).all()) for t in (jacobian, x, lower, upper)):
        raise ValueError('Jacobian, x and bounds must be finite')
    if bool((lower > upper).any() or (x < lower).any() or (x > upper).any()):
        raise ValueError('x must be feasible in ordered bounds')
    return lower, upper


@torch.no_grad()
def box_mgda_direction(jacobian, x, lower, upper):
    """Solve min_d max_i J_i d + ||d||^2/2, lower-x <= d <= upper-x.

    Shapes: J=(particles, 2, variables), x=(particles, variables), bounds=(variables,).
    Returns descent directions, simplex weights, and nonnegative primal-dual gaps.
    Bisection maximizes the scalar concave dual; all arithmetic stays on J.device.
    Only float32/float64 and two objectives are supported, explicitly.
    """
    lower, upper = _validate_box_inputs(jacobian, x, lower, upper)
    lo, hi = lower-x, upper-x
    delta = jacobian[:,0]-jacobian[:,1]

    def at(weight):
        weighted = jacobian[:,1]+weight[:,None]*delta
        direction = torch.maximum(lo, torch.minimum(hi, -weighted))
        return direction, (delta*direction).sum(dim=1)

    left = x.new_zeros(len(x))
    right = x.new_ones(len(x))
    _, derivative0 = at(left)
    _, derivative1 = at(right)
    for _ in range(64 if x.dtype == torch.float64 else 32):
        mid = (left+right)/2
        _, derivative = at(mid)
        left = torch.where(derivative > 0, mid, left)
        right = torch.where(derivative > 0, right, mid)
    weight = (left+right)/2
    weight = torch.where(derivative0 <= 0, torch.zeros_like(weight), weight)
    weight = torch.where(derivative1 >= 0, torch.ones_like(weight), weight)
    direction, _ = at(weight)
    alpha = torch.stack((weight,1-weight),dim=1)
    slopes = torch.einsum('pmn,pn->pm',jacobian,direction)
    weighted_slope = (alpha*slopes).sum(dim=1)
    quadratic = .5*direction.square().sum(dim=1)
    primal = quadratic+slopes.max(dim=1).values
    dual = quadratic+weighted_slope
    # Cancellation near a true stationary point can make the computed tiny
    # direction WORSE than feasible d=0. Compare primal candidates, retaining
    # the original dual lower bound, rather than relaxing the certificate.
    use_zero = primal > 0
    direction = torch.where(use_zero[:,None],torch.zeros_like(direction),direction)
    primal = torch.where(use_zero,torch.zeros_like(primal),primal)
    gap = (primal-dual).clamp_min(0)
    # Finite precision must not silently turn an uncertified QP into a direction.
    allowance = 128*torch.finfo(x.dtype).eps*(1+slopes.abs().max(dim=1).values)
    if not bool(torch.isfinite(direction).all() and torch.isfinite(gap).all()) or bool((gap > allowance).any()):
        raise RuntimeError('Box MGDA direction failed its primal-dual gap check')
    return direction, alpha, gap


class BoxMGDASolver:
    """Independent two-objective particles, finite boxes, and monotone line search.

    ``step_size`` is the initial line-search multiplier in (0,1], not an Adam
    learning rate. ``stationarity_tol`` bounds the feasible QP direction norm;
    it is a numerical first-order condition, not global Pareto optimality.
    ``bound_margin`` explicitly shrinks the box; default 1e-5 matches the legacy
    synthetic solver and avoids singular ZDT derivatives at x0=0.
    Preferences are not used and there is no front-coverage mechanism.
    """
    def __init__(self, problem, step_size=1., n_epoch=500, stationarity_tol=1e-6,
                 armijo=1e-4, backtrack=.5, max_backtracks=40, bound_margin=1e-5, *, jacobian_backend="auto"):
        if problem.n_obj != 2:
            raise ValueError('BoxMGDASolver currently supports exactly two objectives')
        if not all(hasattr(problem, key) for key in ('lbound','ubound')):
            raise ValueError('BoxMGDASolver requires finite box bounds')
        for name, value in [('step_size',step_size),('stationarity_tol',stationarity_tol),
                            ('armijo',armijo),('backtrack',backtrack),('bound_margin',bound_margin)]:
            if not math.isfinite(value):
                raise ValueError(f'{name} must be finite')
        if not 0 < step_size <= 1 or stationarity_tol <= 0 or bound_margin < 0:
            raise ValueError('Require 0 < step_size <= 1, stationarity_tol > 0, bound_margin >= 0')
        if not 0 < armijo < 1 or not 0 < backtrack < 1:
            raise ValueError('armijo and backtrack must lie strictly between zero and one')
        if type(n_epoch) is not int or n_epoch < 1 or type(max_backtracks) is not int or max_backtracks < 0:
            raise ValueError('n_epoch must be a positive integer; max_backtracks a nonnegative integer')
        self.problem, self.step_size, self.n_epoch = problem, step_size, n_epoch
        self.stationarity_tol, self.armijo = stationarity_tol, armijo
        self.backtrack, self.max_backtracks, self.bound_margin = backtrack, max_backtracks, bound_margin
        self.jacobian_backend = jacobian_backend
        self.solver_name = 'BoxMGDA'

    def solve(self, x_init):
        x = torch.as_tensor(x_init).detach().clone()
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self.problem.n_var or x.dtype not in (torch.float32,torch.float64):
            raise ValueError('x_init must be nonempty float32/float64 (particles, n_var)')
        lower = torch.as_tensor(self.problem.lbound,dtype=x.dtype,device=x.device)+self.bound_margin
        upper = torch.as_tensor(self.problem.ubound,dtype=x.dtype,device=x.device)-self.bound_margin
        # Validate feasibility before evaluating potentially undefined objectives.
        box_mgda_direction(x.new_zeros((len(x),2,x.shape[1])),x,lower,upper)
        objective_batches = 0

        def evaluate(value):
            nonlocal objective_batches
            objective_batches += 1
            result = self.problem.evaluate(value)
            if not isinstance(result,torch.Tensor) or result.shape != (len(x),2):
                raise ValueError('Problem must return a Tensor (particles, 2)')
            return result

        def differential(value):
            variable = value.detach().requires_grad_(True)
            losses = evaluate(variable)
            if not bool(torch.isfinite(losses).all()):
                raise RuntimeError('Nonfinite objectives at an accepted iterate')
            jac = get_moo_Jacobian_batch(variable, losses, 2, problem=self.problem,
                                         jacobian_backend=self.jacobian_backend).detach()
            direction, alpha, gap = box_mgda_direction(jac,value,lower,upper)
            return losses.detach(), jac, direction, alpha, gap

        array = lambda t: t.detach().cpu().numpy().copy()
        xs, ys, steps, directions, derivatives, gaps, weights, trials = [array(x)], [], [], [], [], [], [], []
        stop_reason = 'max_epochs'
        for _ in range(self.n_epoch):
            y, jac, direction, alpha, gap = differential(x)
            if not ys:
                ys.append(array(y))
            active = direction.norm(dim=1) > self.stationarity_tol
            if not bool(active.any()):
                stop_reason = 'stationarity_tolerance'
                break
            direction = torch.where(active[:,None],direction,torch.zeros_like(direction))
            slope = torch.einsum('pmn,pn->pm',jac,direction)
            if bool((slope[active].max(dim=1).values >= 0).any()):
                raise RuntimeError('Box MGDA failed to produce strict common descent for an active particle')
            step = torch.where(active,x.new_full((len(x),),self.step_size),x.new_zeros(len(x)))
            pending = active.clone()
            next_x, next_y = x.clone(), y.clone()
            trial_count = torch.zeros(len(x),dtype=torch.int64,device=x.device)
            for _ in range(self.max_backtracks+1):
                candidate = torch.maximum(lower,torch.minimum(upper,x+step[:,None]*direction))
                # Accepted/inactive rows remain fixed while other particles backtrack.
                candidate = torch.where(pending[:,None],candidate,next_x)
                with torch.no_grad():
                    candidate_y = evaluate(candidate)
                trial_count += pending
                sufficient = (candidate_y <= y+self.armijo*step[:,None]*slope).all(dim=1)
                nonincreasing = (candidate_y <= y).all(dim=1)
                moved = (candidate != x).any(dim=1)
                accept = pending & torch.isfinite(candidate_y).all(dim=1) & sufficient & nonincreasing & moved
                next_x[accept], next_y[accept] = candidate[accept], candidate_y[accept]
                pending &= ~accept
                if not bool(pending.any()):
                    break
                step[pending] *= self.backtrack
            if bool(pending.any()):
                raise RuntimeError(f'Box MGDA line search exhausted for particles {pending.nonzero().flatten().tolist()}')
            steps.append(array(step)); directions.append(array(direction)); derivatives.append(array(slope))
            gaps.append(array(gap)); weights.append(array(alpha)); trials.append(array(trial_count))
            x = next_x.detach()
            xs.append(array(x)); ys.append(array(next_y))
        # Certify the returned state, including runs ending at the iteration budget.
        y, _, final_direction, _, final_gap = differential(x)
        return dict(x=array(x),y=array(y),x_history=np.asarray(xs),y_history=np.asarray(ys),
                    n_iter=len(steps),stop_reason=stop_reason,
                    step_sizes=np.asarray(steps).reshape(-1,len(x)),
                    directions=np.asarray(directions).reshape(-1,len(x),x.shape[1]),
                    directional_derivatives=np.asarray(derivatives).reshape(-1,len(x),2),
                    dual_gaps=np.asarray(gaps).reshape(-1,len(x)),
                    weights=np.asarray(weights).reshape(-1,len(x),2),
                    line_search_trials=np.asarray(trials,dtype=np.int64).reshape(-1,len(x)),
                    stationarity_norm=array(final_direction.norm(dim=1)),final_dual_gap=array(final_gap),
                    objective_batches=objective_batches,point_evaluations=objective_batches*len(x),
                    settings=dict(step_size=self.step_size,n_epoch=self.n_epoch,
                        stationarity_tol=self.stationarity_tol,armijo=self.armijo,backtrack=self.backtrack,
                        max_backtracks=self.max_backtracks,bound_margin=self.bound_margin))
