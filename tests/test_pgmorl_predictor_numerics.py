"""Equivalent hyperbolic arithmetic must remain finite for float32 fit inputs."""
import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from libmoon.solver.morl.pgmorl_predictor import (
    hyperbolic_value, hyperbolic_residual, hyperbolic_jacobian,
)


def test_model_and_jacobian_match_original_in_ordinary_range():
    x = np.linspace(0, 1, 17)
    parameters = np.array([7., 3., .4, -2.])
    A,a,b,c = parameters; ez = np.exp(a*(x-b))
    old = A*(ez-1)/(ez+1)+c
    np.testing.assert_allclose(hyperbolic_value(parameters, x),old,rtol=2e-14,atol=2e-14)
    weights=np.linspace(.1,1,len(x));y=np.linspace(-1,1,len(x))
    jac=hyperbolic_jacobian(parameters,x,y,weights)
    numeric=approx_derivative(lambda p:hyperbolic_residual(p,x,y,weights),parameters,method='3-point')
    np.testing.assert_allclose(jac,numeric,rtol=1e-8,atol=1e-8)


@pytest.mark.parametrize('offset', [-5.,5.])
def test_author_parameter_bound_with_float32_inputs(offset):
    parameters=np.array([500.,20.,offset,1.])
    x=np.array([0.,.25,.75,1.],dtype=np.float32)
    weights=np.ones(4);y=np.zeros(4)
    with np.errstate(all='raise'):
        value=hyperbolic_value(parameters,x)
        jac=hyperbolic_jacobian(parameters,x,y,weights)
    assert np.isfinite(value).all() and np.isfinite(jac).all()
    z=np.longdouble(parameters[1])*(x.astype(np.longdouble)-offset)
    decay=np.exp(-np.abs(z));slope=2*decay/(1+decay)**2
    np.testing.assert_allclose(jac[:,1],(parameters[0]*(x-offset)*slope).astype(float),rtol=1e-7,atol=0)
    assert (jac[:,2]<0).all()
