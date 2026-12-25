"""Direct BoTorch parity and the distinction between fit failure and query failure."""
import copy
import json

import numpy as np
import pytest
import torch

pytest.importorskip('botorch.acquisition.multi_objective.logei')
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning
from gpytorch.mlls import ExactMarginalLogLikelihood

from libmoon.solver.mobo import qlogehvi_workflow as qlog


DESIGN = np.array([[.1, .2], [.3, .7], [.6, .4], [.9, .8]])
OPTIONS = dict(mc_samples=8, num_restarts=1, raw_samples=8, maxiter=8, device='cpu')
CONTRACT = dict(identity='qlog-real-backend-contract', bounds=[[0., 0.], [1., 1.]],
                n_obj=2, reference=[3., 3.])


def values(x):
    return np.column_stack((np.square(x).sum(1), np.square(x-1).sum(1)))


def test_real_fit_and_candidate_equal_independent_botorch_program():
    initial_rng = torch.get_rng_state().clone()
    with qlog._randomness(torch.device('cpu')):
        torch.manual_seed(17)
        actual, fit_seconds, acq_seconds = qlog._select_qlogehvi(
            DESIGN, values(DESIGN), CONTRACT['reference'], 2, OPTIONS)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        x = torch.tensor(DESIGN, dtype=torch.float64)
        y, ref = -torch.tensor(values(DESIGN)), -torch.tensor([3., 3.], dtype=torch.float64)
        model = SingleTaskGP(x, y, outcome_transform=Standardize(m=2))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        sampler_seed = int(torch.randint(0, 2**31-1, (1,)).item())
        acquisition = qLogExpectedHypervolumeImprovement(model=model, ref_point=ref.tolist(),
            partitioning=NondominatedPartitioning(ref_point=ref, Y=y),
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([8]), seed=sampler_seed))
        expected, _ = optimize_acqf(acquisition,
            bounds=torch.tensor([[0., 0.], [1., 1.]], dtype=torch.float64), q=2,
            num_restarts=1, raw_samples=8, options={'maxiter': 8}, sequential=False)
    np.testing.assert_array_equal(actual, expected.detach().numpy())
    assert fit_seconds > 0 and acq_seconds > 0
    assert torch.equal(initial_rng, torch.get_rng_state())


def test_fit_failure_keeps_committed_observations_and_can_resume_without_initial_requery(tmp_path, monkeypatch):
    calls = []
    def callback(x):
        calls.extend(x.tolist())
        return values(x)
    original_backend = qlog._load_backend
    backend = copy.copy(original_backend())
    def fail_fit(_):
        raise RuntimeError('controlled GP fit failure before any new query')
    backend.fit = fail_fit
    with monkeypatch.context() as patch:
        patch.setattr(qlog, '_load_backend', lambda: backend)
        with pytest.raises(RuntimeError, match='controlled GP fit failure'):
            qlog.run_qlogehvi(callback, **CONTRACT, seed=3, budget=6, batch=2,
                initial_design=DESIGN, initial_observations=values(DESIGN),
                initial_source='retained-fixed-observations', solver_options=OPTIONS,
                output=tmp_path / 'failed-fit')
    failure = json.loads((tmp_path / 'failed-fit/failure.json').read_text())
    assert failure['phase'] == 'gp_fit_and_acquisition'
    assert failure['completed'] == failure['attempted'] == 4 and not calls
    checkpoint = tmp_path / 'failed-fit/checkpoint.json'
    original = checkpoint.read_bytes()
    final = qlog.resume_qlogehvi(callback, checkpoint, **CONTRACT, output=tmp_path / 'resumed')
    assert len(calls) == final['new_attempted'] == 2
    assert final['completed'] == 6 and final['failed'] == 0 and final['reused_initial'] == 4
    assert checkpoint.read_bytes() == original
    copied = qlog.resume_qlogehvi(lambda _: pytest.fail('A complete checkpoint must not query'),
        tmp_path / 'resumed/checkpoint.json', **CONTRACT, output=tmp_path / 'complete-copy')
    assert copied['completed'] == 6 and copied['new_attempted'] == 2
