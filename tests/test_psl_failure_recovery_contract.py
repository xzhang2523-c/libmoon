"""An observed invalid objective must retain its input and last valid boundary."""
import json

import numpy as np
import pytest
import torch

from libmoon.solver.psl.hv1_workflow import HV1PSLWorkflow
from libmoon.solver.psl.hv2_workflow import HV2PSLWorkflow


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


class Objective:
    n_var = n_obj = 2
    lbound, ubound = np.zeros(2), np.ones(2)

    def __init__(self):
        self.invalid = False
        self.calls = 0
        self.last = None

    def evaluate(self, x):
        self.calls += len(x)
        y = torch.stack((x.square().sum(1)+.1, (x-1).square().sum(1)+.1), 1)
        if self.invalid:
            y[0, 1] = float('nan')
        self.last = y.detach().clone()
        return y


@pytest.mark.parametrize('rule', ['hv1', 'hv2'])
@pytest.mark.parametrize('device', [
    'cpu',
    pytest.param('cuda:0', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='CUDA unavailable')),
])
def test_invalid_objective_preserves_replayable_input_and_boundary(rule, device, tmp_path):
    problem = Objective()
    cls = HV1PSLWorkflow if rule == 'hv1' else HV2PSLWorkflow
    options = dict(reference=[3., 3.]) if rule == 'hv1' else dict(ideal=[0., 0.])
    options.update(identity='failed-PSL-boundary', seed=7, batch_size=4, device=device)
    trainer = cls(problem, **options)
    initial_parameters = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    trainer.step()
    assert all(v.device == torch.device(device) for v in trainer.model.parameters())
    assert not exact(initial_parameters, trainer.model.state_dict())
    checkpoint = tmp_path / 'valid.pt'
    trainer.save(checkpoint)
    original_bytes = checkpoint.read_bytes()
    before_parameters = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    problem.invalid = True
    with pytest.raises(ValueError, match='[Ff]inite'):
        trainer.step()
    assert trainer.completed == 1 and len(trainer.losses) == 1
    assert exact(before_parameters, trainer.model.state_dict())
    receipt = trainer.last_failure
    assert receipt['phase'] == rule + '_loss' and receipt['completed'] == 1
    core = receipt['core_input']
    assert core['objectives'][0][1] == 'nan'
    assert np.asarray(core['directions']).shape == (4, 2)
    assert np.isfinite(core['directions']).all() and (np.asarray(core['directions']) > 0).all()
    np.testing.assert_array_equal(core['objectives'][1:], problem.last[1:].tolist())
    assert json.loads(json.dumps(receipt, allow_nan=False)) == receipt
    calls = problem.calls
    with pytest.raises(RuntimeError, match='checkpoint recovery'):
        trainer.step()
    with pytest.raises(RuntimeError, match='checkpoint recovery'):
        trainer.save(checkpoint)
    assert checkpoint.read_bytes() == original_bytes and problem.calls == calls
    problem.invalid = False
    trainer.load(checkpoint)
    control = cls(problem, **options)
    control.load(checkpoint)
    assert not trainer.failed and trainer.last_failure is None
    assert trainer.step() == control.step() and exact(trainer.state_dict(), control.state_dict())
    inference = cls(problem, **options).load_for_inference(checkpoint)
    calls = problem.calls
    expected = cls(problem, **options)
    expected.load(checkpoint)
    directions = [[.3, .7], [.7, .3]]
    np.testing.assert_array_equal(inference.generate(directions), expected.generate(directions))
    if device.startswith('cuda'):
        cpu = cls(problem, **dict(options, device='cpu')).load_for_inference(checkpoint)
        np.testing.assert_allclose(
            cpu.generate(directions), expected.generate(directions), rtol=1e-5, atol=1e-6)
        with pytest.raises(RuntimeError, match='Inference-only'):
            cpu.step()
    assert problem.calls == calls
    with pytest.raises(RuntimeError, match='Inference-only'):
        inference.step()
    with pytest.raises(RuntimeError, match='Inference-only'):
        inference.save(tmp_path / 'invalid-training.pt')
    assert not (tmp_path / 'invalid-training.pt').exists()
