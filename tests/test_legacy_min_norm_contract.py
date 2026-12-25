"""Analytic convex-hull and finite-budget contracts of the retained solver."""
import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.core.min_norm_solvers_numpy import (
    MinNormSolver, MinNormSolverNumpy, gradient_normalizers,
)


def inputs(cls, matrix):
    matrix=np.asarray(matrix,dtype=np.float64)
    return [[torch.from_numpy(row.copy())] for row in matrix] if cls is MinNormSolver else matrix


@pytest.mark.parametrize('cls',[MinNormSolver,MinNormSolverNumpy])
@pytest.mark.parametrize('algorithm',['find_min_norm_element','find_min_norm_element_FW'])
@pytest.mark.parametrize('matrix,expected',[
    ([[1.,0.],[0.,1.]],[.5,.5]),
    ([[1.,0.],[-1.,0.]],[.5,.5]),
    (np.eye(3),[1/3]*3),
])
def test_analytic_convex_hull_solution_and_reported_cost(cls,algorithm,matrix,expected):
    matrix=np.asarray(matrix,dtype=np.float64)
    weights,cost=getattr(cls,algorithm)(inputs(cls,matrix))
    np.testing.assert_allclose(weights,expected,rtol=0,atol=cls.STOP_CRIT*4)
    assert np.isfinite(weights).all() and (weights>=0).all()
    np.testing.assert_allclose(weights.sum(),1.,rtol=0,atol=1e-12)
    actual=float(np.linalg.norm(weights@matrix)**2)
    np.testing.assert_allclose(float(cost),actual,rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('cls',[MinNormSolver,MinNormSolverNumpy])
@pytest.mark.parametrize('algorithm',['find_min_norm_element','find_min_norm_element_FW'])
def test_zero_iteration_budget_returns_initial_feasible_pair(cls,algorithm,monkeypatch):
    monkeypatch.setattr(cls,'MAX_ITER',0)
    weights,cost=getattr(cls,algorithm)(inputs(cls,np.eye(3)))
    np.testing.assert_array_equal(weights,[.5,.5,0.])
    assert float(cost)==.5


@pytest.mark.parametrize('cls',[MinNormSolver,MinNormSolverNumpy])
def test_endpoint_convention_keeps_attained_cost_consistent(cls):
    for matrix,expected in [([[1.,0.],[3.,0.]],[.999,.001]),([[3.,0.],[1.,0.]],[.001,.999])]:
        matrix=np.asarray(matrix,dtype=np.float64)
        weights,cost=cls.find_min_norm_element(inputs(cls,matrix))
        np.testing.assert_allclose(weights,expected,rtol=0,atol=1e-15)
        np.testing.assert_allclose(float(cost),np.linalg.norm(weights@matrix)**2,rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('cls',[MinNormSolver,MinNormSolverNumpy])
def test_simplex_projection_satisfies_independent_kkt_conditions(cls):
    for y in [np.array([-.2,.1,2.]),np.array([.2,.2,.2]),np.array([-.5,-1.,-.75])]:
        z=cls._projection2simplex(y)
        assert (z>=0).all()
        np.testing.assert_allclose(z.sum(),1.,rtol=0,atol=1e-14)
        active=z>1e-12
        dual=(y-z)[active][0]
        np.testing.assert_allclose((y-z)[active],dual,rtol=0,atol=1e-14)
        assert ((y-z)[~active]<=dual+1e-14).all()


@pytest.mark.parametrize('mode',['l2','loss','loss+','none'])
def test_normalizers_match_explicit_block_norms(mode):
    grads={'a':[torch.tensor([3.,4.]),torch.tensor([12.])], 'b':[torch.tensor([0.,2.]) ]}
    losses={'a':2.,'b':3.}
    actual=gradient_normalizers(grads,losses,mode)
    norms={'a':13.,'b':2.}
    expected={k:(norms[k] if mode=='l2' else losses[k] if mode=='loss' else
                 norms[k]*losses[k] if mode=='loss+' else 1.) for k in grads}
    assert actual.keys()==expected.keys()
    for k in actual:np.testing.assert_allclose(float(actual[k]),expected[k],rtol=0,atol=1e-12)


def test_invalid_normalizer_is_an_explicit_error():
    with pytest.raises(ValueError,match='[Nn]ormalization'):
        gradient_normalizers({'task':[torch.ones(2)]},{'task':1.},'unknown')


@pytest.mark.parametrize('cls',[MinNormSolver,MinNormSolverNumpy])
@pytest.mark.parametrize('algorithm',['find_min_norm_element','find_min_norm_element_FW'])
def test_single_gradient_and_large_scale_have_finite_attained_cost(cls,algorithm):
    solver=getattr(cls,algorithm)
    weights,cost=solver(inputs(cls,[[3.,4.]]))
    np.testing.assert_array_equal(weights,[1.]);assert cost==25.
    matrix=np.eye(2)*1e5
    weights,cost=solver(inputs(cls,matrix))
    np.testing.assert_allclose(weights,[.5,.5],rtol=0,atol=1e-12)
    np.testing.assert_allclose(cost,5e9,rtol=1e-12)


@pytest.mark.parametrize('cls',[MinNormSolver,MinNormSolverNumpy])
@pytest.mark.parametrize('bad',[[],[[float('nan'),1.],[2.,3.]],[[1.,2.],[3.]]])
def test_invalid_gradients_fail_before_returning_coefficients(cls,bad):
    with pytest.raises((ValueError,TypeError),match='gradient|shape|sequence|inhomogeneous'):
        cls.find_min_norm_element(bad)


@pytest.mark.parametrize('cls',[MinNormSolver,MinNormSolverNumpy])
def test_one_iteration_returns_a_feasible_new_direction(cls,monkeypatch):
    monkeypatch.setattr(cls,'MAX_ITER',1)
    matrix=np.eye(3)
    weights,cost=cls.find_min_norm_element(inputs(cls,matrix))
    assert np.isfinite(weights).all() and (weights>=0).all()
    np.testing.assert_allclose(weights.sum(),1.,rtol=0,atol=1e-12)
    assert weights[2]>0 and cost<.5
    np.testing.assert_allclose(cost,np.linalg.norm(weights@matrix)**2,rtol=1e-12,atol=1e-12)
