"""Same-observation qLogNParEGO fit and acquisition against BoTorch."""
import numpy as np
import pytest
import torch

pytest.importorskip('botorch.acquisition.multi_objective.parego')

# Four existing RE21 unit-design/response pairs from the G3 saved initial panel;
# this test does not call an objective function.
UNIT = np.array([
    [.09491784870624542, .5806518793106079, .15539802610874176, .3261590003967285],
    [.7865216732025146, .4932672381401062, .7016730308532715, .5410410165786743],
    [.5150133371353149, .7916371822357178, .32133397459983826, .17083458602428436],
    [.3232743442058563, .12615807354450226, .7740785479545593, .9463701844215393],
])
VALUES = np.array([
    [.1476246968419807, .5701843551159741], [.3478746068121404, .43775659689678514],
    [.26538081152090204, .48041711380106544], [.23687190014366025, .6206930103762452],
])
PROBE = [.31, .47, .62, .73]


@pytest.mark.parametrize('seed', [0, 1, 2])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_fitted_qlognparego_matches_direct_botorch(seed, device, monkeypatch):
    from botorch.acquisition.multi_objective.parego import qLogNParEGO
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.sampling import sample_simplex
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from libmoon.solver.mobo import qlognparego_workflow as adapted

    target = torch.device('cuda', torch.cuda.current_device()) if device == 'cuda' else torch.device('cpu')
    backend = adapted._load_backend()
    observed = {}
    def inspect_acquisition(*, acq_function, bounds, q, **kwargs):
        assert q == 1 and bounds.device == target
        probe = torch.tensor([[PROBE]], dtype=torch.float64, device=target, requires_grad=True)
        value = acq_function(probe)
        gradient = torch.autograd.grad(value.sum(), probe)[0]
        observed['value'] = value.detach()
        observed['gradient'] = gradient.detach()
        observed['weights'] = acq_function.scalarization_weights.detach().clone()
        observed['model'] = {k: v.detach().clone() for k, v in acq_function.model.state_dict().items()}
        return probe.detach()[0], value.detach()
    backend.optimize = inspect_acquisition
    monkeypatch.setattr(adapted, '_load_backend', lambda: backend)
    options = dict(device=device, mc_samples=8, num_restarts=1, raw_samples=4, maxiter=4)
    with adapted._randomness(target):
        torch.manual_seed(seed)
        points, _, _, trace = adapted._select_qlognparego(UNIT, VALUES, [1.4, 1.4], 1, options)
    np.testing.assert_array_equal(points, np.array([PROBE]))
    assert trace['candidates'][0]['pending_count'] == 0

    # Construct and fit the upstream model/acquisition directly, without using
    # the adapter's fit, sampling, or acquisition helpers.
    with adapted._randomness(target):
        torch.manual_seed(seed)
        x = torch.tensor(UNIT, dtype=torch.float64, device=target)
        y = -torch.tensor(VALUES, dtype=torch.float64, device=target)
        model = SingleTaskGP(x, y, outcome_transform=Standardize(m=2))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        weights = sample_simplex(d=2, dtype=x.dtype, device='cpu').view(-1).to(target)
        sampler_seed = int(torch.randint(0, 2**31 - 1, (1,), device='cpu').item())
        native = qLogNParEGO(model=model, X_baseline=x, scalarization_weights=weights,
            X_pending=None, sampler=SobolQMCNormalSampler(sample_shape=torch.Size([8]), seed=sampler_seed),
            prune_baseline=False, cache_root=True)
        probe = torch.tensor([[PROBE]], dtype=torch.float64, device=target, requires_grad=True)
        value = native(probe)
        gradient = torch.autograd.grad(value.sum(), probe)[0]
    torch.testing.assert_close(observed['weights'], weights, rtol=0, atol=0)
    torch.testing.assert_close(observed['value'], value, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(observed['gradient'], gradient, rtol=1e-10, atol=1e-12)
    assert torch.isfinite(value).all() and torch.isfinite(gradient).all()
    for key, expected in model.state_dict().items():
        torch.testing.assert_close(observed['model'][key], expected, rtol=1e-10, atol=1e-12)
