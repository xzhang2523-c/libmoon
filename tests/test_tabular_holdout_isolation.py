"""Observe actual model calls rather than trusting reported evaluation counters."""
from pathlib import Path
import runpy

import pytest
import torch

import scripts.tabular_final_training as final


# Load the shared fixture by file path: installed-wheel checks deliberately use
# pytest's importlib mode, which does not add the tests directory to sys.path.
fixture = runpy.run_path(str(Path(__file__).with_name('test_tabular_final_training.py')))['fixture']


@pytest.mark.parametrize('scheme', ['preference_conditioned', 'independent_fixed_preference_bank'])
def test_fixed_budget_training_never_forwards_validation_rows(tmp_path, monkeypatch, scheme):
    plan, job, train, validation = fixture(scheme)
    # Distinct held-out inputs make any accidental validation forward observable.
    validation.x = torch.full_like(validation.x, 12345.0)
    make_model = final.initialized_network
    calls = []

    def observed_model(*args, **kwargs):
        model = make_model(*args, **kwargs)

        def check_inputs(module, inputs):
            batch = inputs[0].detach().cpu()
            assert not torch.any(batch == 12345.0), 'Validation data reached final training forward'
            # Every row must be an actual training row, not just lack the marker.
            assert torch.all((batch[:, None, :] == train.x[None, :, :]).all(-1).any(-1))
            calls.append(len(batch))

        model.register_forward_pre_hook(check_inputs)
        return model

    monkeypatch.setattr(final, 'initialized_network', observed_model)
    result = final.train_final(plan, job['job_id'], tmp_path / 'training',
                               train=train, validation=validation,
                               protocol_digest='heldout-isolation-fixture')
    assert result['status'] == 'completed'
    assert len(calls) == 4 * job['model_count']
    assert sum(calls) == len(train.x) * job['epochs'] * job['model_count']
    assert result['validation_forward_examples'] == result['test_forward_examples'] == 0
