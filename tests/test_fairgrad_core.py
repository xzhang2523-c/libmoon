import numpy as np
import pytest
import torch
from libmoon.solver.gradient.methods.core.fairgrad_core import FairGradCore


@pytest.mark.parametrize('alpha',[.5,1.,2.])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_orthogonal_closed_form(alpha,dtype):
    norms=np.array([1.,2.,4.]);j=torch.diag(torch.tensor(norms,dtype=dtype))
    core=FairGradCore(3,alpha=alpha,max_norm=0);direction=core.get_gradient(j)
    expected_weights=norms**(-2*alpha/(alpha+1))
    np.testing.assert_allclose(core.last_diagnostics['fairgrad_weights'],expected_weights,atol=2e-5,rtol=2e-5)
    np.testing.assert_allclose(direction.numpy(),3*expected_weights*norms,atol=2e-5,rtol=2e-5)
    assert direction.dtype==dtype and core.updates==1
    # Weights are positive utility coefficients, not simplex weights.
    assert abs(core.last_diagnostics['fairgrad_weight_sum']-1)>1e-3


def test_state_configuration_and_nonfinite_rejection():
    core=FairGradCore(3);core.get_gradient(torch.eye(3));saved=core.state_dict()
    restored=FairGradCore(3);restored.load_state_dict(saved);assert restored.updates==1
    with pytest.raises(ValueError):FairGradCore(3,alpha=2).load_state_dict(saved)
    with pytest.raises(ValueError):core.get_gradient(torch.full((3,4),float('nan')))
    with pytest.raises(ValueError):core.get_gradient(torch.eye(2))
