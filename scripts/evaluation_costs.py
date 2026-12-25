"""Scoped audit counters and a budget-enforced NSGA-II adapter.

Counters measure actual calls, not FLOPs. Audit overhead is not a timing result.
Use in a single-threaded worker process; patches are restored on context exit.
"""
from contextlib import ExitStack
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import cvxpy
import cvxopt.solvers
import cvxopt.glpk
import libmoon.solver.gradient.methods.base_solver as base


class CostAudit:
    def __init__(self, problem, point_budget):
        self.problem=problem
        self.point_budget=point_budget
        self.points=0
        self.events=[]
        self.parents=[]
        self.evaluations=[]
        self.stack=ExitStack()

    def wrap(self, kind, function):
        def call(*args, **kwargs):
            event=dict(id=len(self.events),kind=kind,parent=self.parents[-1] if self.parents else None,status='running')
            self.events.append(event);self.parents.append(event['id'])
            try:
                result=function(*args, **kwargs)
                event['status']='ok'
                return result
            except Exception as exc:
                event.update(status='failed',error_type=type(exc).__name__,error=str(exc))
                raise
            finally:
                self.parents.pop()
        return call

    def __enter__(self):
        evaluate=self.problem.evaluate
        def counted(x,*args,**kwargs):
            rows=len(x)
            if self.points+rows>self.point_budget:
                raise RuntimeError('Objective point budget would be exceeded')
            self.points+=rows
            y=evaluate(x,*args,**kwargs)
            convert=lambda a:a.detach().cpu().numpy().copy() if isinstance(a,torch.Tensor) else np.array(a,copy=True)
            self.evaluations.append(dict(x=convert(x),y=convert(y),
                requires_grad=bool(isinstance(y,torch.Tensor) and y.requires_grad)))
            return y
        self.stack.enter_context(patch.object(self.problem,'evaluate',self.wrap('objective_batch',counted)))
        for obj,name,kind in [(torch.autograd,'grad','autograd_vjp'),
            (torch.autograd,'backward','autograd_backward'),
            (base,'get_moo_Jacobian_batch','jacobian_batch'),
            (cvxpy.Problem,'solve','cvxpy_solve'),
            (cvxopt.solvers,'lp','cvxopt_lp'),(cvxopt.solvers,'qp','cvxopt_qp'),
            (cvxopt.glpk,'lp','glpk_lp')]:
            self.stack.enter_context(patch.object(obj,name,self.wrap(kind,getattr(obj,name))))
        return self

    def __exit__(self,*args):
        return self.stack.__exit__(*args)

    def summary(self):
        counts=Counter(e['kind'] for e in self.events)
        solver_kinds={'cvxpy_solve','cvxopt_lp','cvxopt_qp','glpk_lp'}
        roots=0
        for event in self.events:
            if event['kind'] not in solver_kinds:continue
            parent=event['parent'];nested=False
            while parent is not None:
                ancestor=self.events[parent]
                nested |= ancestor['kind'] in solver_kinds
                parent=ancestor['parent']
            roots+=not nested
        return dict(objective_points=self.points,objective_batches=counts['objective_batch'],
            gradient_enabled_points=sum(len(e['x']) for e in self.evaluations if e['requires_grad']),
            no_grad_points=sum(len(e['x']) for e in self.evaluations if not e['requires_grad']),
            jacobian_batches=counts['jacobian_batch'],autograd_vjp_calls=counts['autograd_vjp'],
            autograd_backward_calls=counts['autograd_backward'],solver_requests=roots,
            cvxpy_calls=counts['cvxpy_solve'],cvxopt_lp_calls=counts['cvxopt_lp'],
            cvxopt_qp_calls=counts['cvxopt_qp'],glpk_backend_calls=counts['glpk_lp'],
            failed_events=sum(e['status']=='failed' for e in self.events))


def run_nsga2(problem,initial,seed,budget):
    from pymoo.core.problem import Problem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    class Adapter(Problem):
        def _evaluate(self,x,out,*args,**kwargs):
            out['F']=problem.evaluate(x)
    adapter=Adapter(n_var=problem.n_var,n_obj=problem.n_obj,xl=problem.lbound,xu=problem.ubound)
    size=len(initial)
    algorithm=NSGA2(pop_size=size,n_offsprings=size,sampling=initial.copy(),
        crossover=SBX(prob=.9,eta=15,prob_var=.5),
        mutation=PM(prob=.9,eta=20,prob_var=1/problem.n_var),eliminate_duplicates=True)
    algorithm.setup(adapter,termination=('n_eval',budget),seed=seed,verbose=False)
    while algorithm.evaluator.n_eval<budget:
        infills=algorithm.ask()
        if infills is None or not len(infills):raise RuntimeError('No unevaluated offspring before budget exhausted')
        remaining=budget-algorithm.evaluator.n_eval
        if len(infills)>remaining:infills=infills[:remaining]
        algorithm.evaluator.eval(adapter,infills)
        algorithm.tell(infills=infills)
    assert algorithm.evaluator.n_eval==budget
    x,y=algorithm.pop.get('X'),algorithm.pop.get('F')
    assert len(x)==size
    return dict(x=x,y=y,n_eval=algorithm.evaluator.n_eval)
