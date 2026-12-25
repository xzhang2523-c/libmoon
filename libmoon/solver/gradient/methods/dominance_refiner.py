"""Opt-in, finite-step dominance refinement for independent two-objective points.

For each target objective, minimize its linear model plus ||d||²/2 subject to
the other objective's linear model being nonincreasing and x+d staying in bounds.
Actual objectives, not the linear model alone, decide whether a move is accepted.
"""
import math
import numpy as np
import torch

from .box_mgda_solver import _validate_box_inputs
from libmoon.util.gradient import get_moo_Jacobian_batch


@torch.no_grad()
def dominance_directions(jacobian, x, lower, upper):
    """Two box/halfspace QPs, one for each target objective, on the input device.

    Returns (directions[p, target, n], multipliers[p, target], gaps[p, target]).
    Only independent two-objective float32/float64 inputs are supported. Gaps
    certify the convex linearized subproblem, not feasibility for nonlinear losses.
    """
    lower,upper=_validate_box_inputs(jacobian,x,lower,upper)
    lo,hi=lower-x,upper-x
    directions,multipliers,gaps=[],[],[]
    for target in range(2):
        g,h=jacobian[:,target],jacobian[:,1-target]

        def at(lam):
            d=torch.maximum(lo,torch.minimum(hi,-g-lam[:,None]*h))
            return d,(h*d).sum(dim=1)

        zero=x.new_zeros(len(x))
        unconstrained,slope0=at(zero)
        constrained=slope0>0
        left=zero.clone(); right=x.new_ones(len(x))
        # The derivative of the concave dual is h @ d(lambda), nonincreasing.
        for _ in range(64):
            _,slope=at(right)
            needs=constrained & (slope>0)
            if not bool(needs.any()): break
            right[needs]*=2
        else:
            raise RuntimeError('Dominance QP could not bracket a feasible multiplier')
        for _ in range(64 if x.dtype==torch.float64 else 32):
            mid=(left+right)/2
            _,slope=at(mid)
            left=torch.where(slope>0,mid,left)
            right=torch.where(slope>0,right,mid)
        lam=torch.where(constrained,right,zero)
        d,other_slope=at(lam)
        d=torch.where(constrained[:,None],d,unconstrained)
        target_slope=(g*d).sum(dim=1)
        gap=(-lam*other_slope).clamp_min(0)
        allowance=256*torch.finfo(x.dtype).eps*(1+target_slope.abs())
        if (not bool(torch.isfinite(d).all() and torch.isfinite(gap).all())
                or bool((other_slope>0).any()) or bool((gap>allowance).any())):
            raise RuntimeError('Dominance QP failed feasibility or primal-dual gap certification')
        directions.append(d); multipliers.append(lam); gaps.append(gap)
    return torch.stack(directions,1),torch.stack(multipliers,1),torch.stack(gaps,1)


class DominanceRefiner:
    """Postprocess a solution set, accepting only observed Pareto improvements.

    A step must keep BOTH actual objective values nonincreasing and decrease its
    target by more than improvement_tol * max(1, abs(current target)). The target
    also satisfies Armijo. Failed trials are rejected; 'line_search_blocked' is
    not a stationarity/optimality certificate. No preferences or diversity term.
    """
    def __init__(self,problem,n_epoch=50,step_size=1.,direction_tol=1e-6,
                 improvement_tol=1e-12,armijo=1e-4,backtrack=.5,max_backtracks=30,
                 bound_margin=1e-5):
        if problem.n_obj!=2 or not all(hasattr(problem,k) for k in ('lbound','ubound')):
            raise ValueError('DominanceRefiner requires two objectives and finite box bounds')
        values=(step_size,direction_tol,improvement_tol,armijo,backtrack,bound_margin)
        if not all(math.isfinite(v) for v in values): raise ValueError('Settings must be finite')
        if not 0<step_size<=1 or direction_tol<=0 or improvement_tol<0 or bound_margin<0:
            raise ValueError('Invalid step size, direction/improvement tolerance or margin')
        if not 0<armijo<1 or not 0<backtrack<1: raise ValueError('Armijo/backtrack must lie in (0,1)')
        if type(n_epoch) is not int or n_epoch<1 or type(max_backtracks) is not int or max_backtracks<0:
            raise ValueError('Invalid iteration/backtracking budget')
        self.problem=problem
        self.settings=dict(n_epoch=n_epoch,step_size=step_size,direction_tol=direction_tol,
            improvement_tol=improvement_tol,armijo=armijo,backtrack=backtrack,
            max_backtracks=max_backtracks,bound_margin=bound_margin)

    def solve(self,x_init):
        cfg=self.settings
        x=torch.as_tensor(x_init).detach().clone()
        if x.ndim!=2 or x.shape[0]==0 or x.shape[1]!=self.problem.n_var or x.dtype not in (torch.float32,torch.float64):
            raise ValueError('Expected nonempty float32/float64 x (particles, n_var)')
        lower=torch.as_tensor(self.problem.lbound,dtype=x.dtype,device=x.device)+cfg['bound_margin']
        upper=torch.as_tensor(self.problem.ubound,dtype=x.dtype,device=x.device)-cfg['bound_margin']
        _validate_box_inputs(x.new_zeros((len(x),2,x.shape[1])),x,lower,upper)
        count=0

        def evaluate(value):
            nonlocal count
            count+=1
            y=self.problem.evaluate(value)
            if not isinstance(y,torch.Tensor) or y.shape!=(len(x),2):
                raise ValueError('Problem must return Tensor (particles, 2)')
            return y

        def differential(value):
            var=value.detach().requires_grad_(True)
            y=evaluate(var)
            if not bool(torch.isfinite(y).all()): raise RuntimeError('Nonfinite accepted objectives')
            jac=get_moo_Jacobian_batch(var,y,2).detach()
            ds,lams,gaps=dominance_directions(jac,value,lower,upper)
            return y.detach(),jac,ds,lams,gaps

        array=lambda value:value.detach().cpu().numpy().copy()
        xs,ys=[array(x)],[]
        log={k:[] for k in ('directions','slopes','targets','step_sizes','multipliers','dual_gaps','trial_counts')}
        statuses=['max_epochs']*len(x)
        stop='max_epochs'
        for _ in range(cfg['n_epoch']):
            y,jac,ds,lams,gaps=differential(x)
            if not ys: ys.append(array(y))
            target_slopes=torch.einsum('pmn,pmn->pm',jac,ds)
            eligible=(ds.norm(dim=2)>cfg['direction_tol']) & (target_slopes<0)
            # Try the largest predicted target reduction first, then the other.
            order=torch.where(eligible,-target_slopes,torch.full_like(target_slopes,-torch.inf)).argsort(dim=1,descending=True)
            accepted=torch.zeros(len(x),dtype=torch.bool,device=x.device)
            next_x,next_y=x.clone(),y.clone()
            chosen_d=torch.zeros_like(x); chosen_slope=torch.zeros_like(y)
            chosen_target=torch.full((len(x),),-1,dtype=torch.int64,device=x.device)
            chosen_step=x.new_zeros(len(x)); chosen_lam=x.new_zeros(len(x)); chosen_gap=x.new_zeros(len(x))
            attempts=torch.zeros((len(x),2),dtype=torch.int64,device=x.device)
            rows=torch.arange(len(x),device=x.device)
            for rank in range(2):
                target=order[:,rank]
                d=ds[rows,target]; slopes=torch.einsum('pmn,pn->pm',jac,d)
                pending=eligible[rows,target] & ~accepted
                step=x.new_full((len(x),),cfg['step_size'])
                for _ in range(cfg['max_backtracks']+1):
                    if not bool(pending.any()): break
                    proposal=torch.maximum(lower,torch.minimum(upper,x+step[:,None]*d))
                    candidate=torch.where(pending[:,None],proposal,next_x)
                    with torch.no_grad(): candidate_y=evaluate(candidate)
                    attempts[rows[pending],target[pending]]+=1
                    old_target=y[rows,target]; new_target=candidate_y[rows,target]
                    sufficient=new_target<=old_target+cfg['armijo']*step*slopes[rows,target]
                    meaningful=old_target-new_target>cfg['improvement_tol']*old_target.abs().clamp_min(1)
                    ok=pending & torch.isfinite(candidate_y).all(1) & (candidate_y<=y).all(1) & sufficient & meaningful
                    next_x[ok],next_y[ok]=candidate[ok],candidate_y[ok]
                    chosen_d[ok],chosen_slope[ok]=d[ok],slopes[ok]
                    chosen_target[ok],chosen_step[ok]=target[ok],step[ok]
                    chosen_lam[ok],chosen_gap[ok]=lams[rows[ok],target[ok]],gaps[rows[ok],target[ok]]
                    accepted|=ok; pending&=~ok
                    step[pending]*=cfg['backtrack']
            statuses=['accepted' if bool(accepted[i]) else ('line_search_blocked' if bool(eligible[i].any())
                       else 'linear_direction_tolerance') for i in range(len(x))]
            if not bool(accepted.any()):
                stop='no_accepted_improvement'
                # Keep terminal failed trial counts separately from accepted states.
                break
            for key,value in zip(log,(chosen_d,chosen_slope,chosen_target,chosen_step,chosen_lam,chosen_gap,attempts)):
                log[key].append(array(value))
            x=next_x.detach(); xs.append(array(x)); ys.append(array(next_y))
        else:
            attempts=torch.zeros((len(x),2),dtype=torch.int64,device=x.device)
            statuses=['max_epochs' if s=='accepted' else s for s in statuses]
        final_y,_,final_ds,_,final_gaps=differential(x)
        shape={'directions':(len(x),x.shape[1]),'slopes':(len(x),2),'targets':(len(x),),
               'step_sizes':(len(x),),'multipliers':(len(x),),'dual_gaps':(len(x),),'trial_counts':(len(x),2)}
        result={k:np.asarray(v,dtype=np.int64 if k in ('targets','trial_counts') else None).reshape((-1,)+shape[k])
                for k,v in log.items()}
        result.update(x=array(x),y=array(final_y),x_history=np.asarray(xs),y_history=np.asarray(ys),
            n_iter=len(xs)-1,stop_reason=stop,particle_status=statuses,
            terminal_trial_counts=array(attempts),final_direction_norm=array(final_ds.norm(dim=2)),
            final_dual_gap=array(final_gaps),objective_batches=count,point_evaluations=count*len(x),settings=cfg.copy())
        return result
