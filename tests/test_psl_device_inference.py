"""Public predictor reload must not silently become a cross-device resume."""
import numpy as np
import pytest
import torch

from libmoon.solver.psl.workflow import ConditionalPSLWorkflow
from libmoon.solver.psl.hv1_workflow import HV1PSLWorkflow


class Problem:
    n_var = n_obj = 2
    lbound = np.zeros(2)
    ubound = np.ones(2)

    def evaluate(self, x):
        return torch.stack((x.square().sum(1), (x - 1).square().sum(1)), dim=1)


@pytest.mark.parametrize('method', ['tche', 'hv1'])
def test_predictor_reload_is_explicitly_inference_only(method, tmp_path):
    def make(identity='tensor-device-fixture'):
        if method == 'hv1':
            return HV1PSLWorkflow(Problem(), identity=identity, reference=[3., 3.],
                                 seed=2, batch_size=4)
        return ConditionalPSLWorkflow(Problem(), identity=identity, seed=2, batch_size=4)
    original = make()
    original.step()
    preferences = [[.3, .7], [.7, .3]]
    checkpoint = tmp_path / 'predictor.pt'
    original.save(checkpoint)
    loaded = make().load_for_inference(checkpoint)
    np.testing.assert_array_equal(original.generate(preferences), loaded.generate(preferences))
    assert loaded.completed == 1
    with pytest.raises(RuntimeError, match='Inference-only'):
        loaded.step()
    with pytest.raises(RuntimeError, match='Inference-only'):
        loaded.state_dict()
    with pytest.raises(ValueError, match='contract'):
        make('other-problem').load_for_inference(checkpoint)
    # Native training reload remains separately supported and restores Adam.
    resumed = make()
    resumed.load(checkpoint)
    original.step()
    resumed.step()
    np.testing.assert_array_equal(original.generate(preferences), resumed.generate(preferences))
