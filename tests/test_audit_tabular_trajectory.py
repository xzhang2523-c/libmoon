import numpy as np
import pytest
import torch

from scripts.audit_tabular_trajectory import objective_reference, exact_state


def test_hand_objective_reference_uses_all_rows_not_group_denominators():
    # At logit 0 every score is tanh(1/2). Two versus one positive rows.
    values=objective_reference([0,0,0,0],[1,1,1,0],[0,0,1,1])
    np.testing.assert_allclose(values,[np.log(2),np.tanh(.5)/4],rtol=1e-15)


def test_extreme_logits_are_finite_and_absent_positive_labels_zero_surrogate():
    values=objective_reference([-1000,1000],[0,0],[0,1])
    np.testing.assert_array_equal(values,[500.,0.])


@pytest.mark.parametrize('damage',['moment','step','configuration','shape','dtype'])
def test_nested_optimizer_state_comparison_rejects_changes(damage):
    expected={'state':{0:{'step':torch.tensor(3.),'exp_avg':torch.tensor([.1,.2])}},'betas':(.9,.999)}
    import copy
    actual=copy.deepcopy(expected)
    if damage=='moment':actual['state'][0]['exp_avg'][0]+=.01
    elif damage=='step':actual['state'][0]['step']+=1
    elif damage=='configuration':actual['betas']=(.5,.999)
    elif damage=='shape':actual['state'][0]['exp_avg']=torch.tensor([[.1,.2]])
    else:actual['state'][0]['exp_avg']=actual['state'][0]['exp_avg'].double()
    with pytest.raises(ValueError):exact_state(actual,expected)
