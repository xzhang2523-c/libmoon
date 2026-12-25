"""Small public analytic MOO cases with explicit mathematical properties.

These are library examples, except for the reused named VLMOP2 benchmark.
PL refers to each simplex scalarization, not to an unspecified vector merit.
"""
import numpy as np
import torch

from libmoon.problem.synthetic.mop import BaseMOP
from libmoon.problem.synthetic.vlmop import VLMOP2


def simplex_weights(weights, count):
    weights=np.asarray(weights,dtype=np.float64)
    if weights.shape[-1]!=count or not np.isfinite(weights).all() or (weights<0).any() or not np.allclose(weights.sum(-1),1,rtol=0,atol=1e-12):
        raise ValueError('Reference requires nonnegative simplex scalarization weights')
    return weights


class CommonQuadratic(BaseMOP):
    """f_i=.5(x-a_i)^T Q(x-a_i)+1 with common positive-definite diagonal Q."""
    def __init__(self,n_obj=2):
        if n_obj not in (2,3):raise ValueError('This example defines two or three objectives')
        n=n_obj
        super().__init__(n_var=n,n_obj=n_obj,lbound=-3*np.ones(n),ubound=3*np.ones(n))
        self.problem_name=f'Convex-{n_obj}'
        self.centers=(np.array([[-.75,0],[.75,0]]) if n_obj==2 else
                      np.array([[-.75,0,0],[0,.75,0],[0,0,-.75]]))
        self.diagonal=np.array([1.,4.]) if n_obj==2 else np.array([1.,2.,4.])
    def _evaluate_numpy(self,x):
        delta=x[:,None,:]-self.centers
        return .5*(delta**2*self.diagonal).sum(-1)+1
    def _evaluate_torch(self,x):
        delta=x[:,None,:]-torch.as_tensor(self.centers,dtype=x.dtype,device=x.device)
        return .5*(delta.square()*torch.as_tensor(self.diagonal,dtype=x.dtype,device=x.device)).sum(-1)+1
    def scalarization_reference(self,weights):return simplex_weights(weights,self.n_obj)@self.centers
    def reference_residual(self,x,weights):return np.linalg.norm(np.asarray(x)-self.scalarization_reference(weights),axis=-1)


class ScalarizedPLLeastSquares(BaseMOP):
    """Convex rank-deficient least squares: PL for each simplex scalarization."""
    def __init__(self):
        super().__init__(n_var=4,n_obj=2,lbound=-3*np.ones(4),ubound=3*np.ones(4))
        self.problem_name='PL-candidate'
        self.A=np.array([[1.,0,1,0],[0,2,0,0]])
        self.targets=np.array([[-.5,-1],[.5,1.]])
        self.pl_constant=float(np.linalg.eigvalsh(self.A@self.A.T).min())
    def _evaluate_numpy(self,x):return .5*np.square((x@self.A.T)[:,None,:]-self.targets).sum(-1)+1
    def _evaluate_torch(self,x):
        A=torch.as_tensor(self.A,dtype=x.dtype,device=x.device)
        b=torch.as_tensor(self.targets,dtype=x.dtype,device=x.device)
        return .5*((x@A.T)[:,None,:]-b).square().sum(-1)+1
    def scalarization_reference(self,weights):
        return (simplex_weights(weights,2)@self.targets)@np.linalg.pinv(self.A).T
    def reference_residual(self,x,weights):
        return np.linalg.norm(np.asarray(x)@self.A.T-simplex_weights(weights,2)@self.targets,axis=-1)


class QuasiConvexLog(CommonQuadratic):
    """1+log(1+q_i), preserving Pareto order but changing weights/ray geometry."""
    def __init__(self):super().__init__(2);self.problem_name='Quasi-convex'
    def _evaluate_numpy(self,x):return 1+np.log(super()._evaluate_numpy(x))
    def _evaluate_torch(self,x):return 1+torch.log(super()._evaluate_torch(x))
    def scalarization_reference(self,weights):
        raise ValueError('A monotone transform does not preserve weighted-sum minimizers')
    def reference_residual(self,x,weights):
        raise ValueError('No same-weight quadratic reference for transformed objectives')


def make_property_case(name):
    """Construct the explicit case, without loading any external dataset."""
    if name=='vlmop2':return VLMOP2(n_var=2)
    if name=='convex2':return CommonQuadratic(2)
    if name=='convex3':return CommonQuadratic(3)
    if name=='pl_candidate':return ScalarizedPLLeastSquares()
    if name=='quasiconvex':return QuasiConvexLog()
    raise ValueError('Choose vlmop2, convex2, convex3, pl_candidate or quasiconvex')
