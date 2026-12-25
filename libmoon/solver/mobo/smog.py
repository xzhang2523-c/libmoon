"""SMOG (Papenmeier & Tighineanu, arXiv:2601.22131v2), equations 6-10.

Exact dense multi-output GPs. Flatten point-major, then objective, throughout.
The BO adapter supplies maximization values to this module's target model.
"""

import math

import numpy as np
import torch
from torch import nn
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal


def validate_tasks(tasks, dimension, n_obj):
    """Validate before any paid query and make a JSON-safe snapshot."""
    if not isinstance(tasks, (list, tuple)) or not tasks:
        raise ValueError("SMOG requires a nonempty list of meta_tasks")
    result = []
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {"unit_x", "y"}:
            raise ValueError("Each SMOG task requires unit_x and y")
        x, y = (np.asarray(task[key], dtype=float) for key in ("unit_x", "y"))
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] != dimension
            or y.shape != (len(x), n_obj)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or (x < 0).any()
            or (x > 1).any()
        ):
            raise ValueError("Invalid SMOG meta-task unit design or objectives")
        result.append(dict(unit_x=x.tolist(), y=y.tolist()))
    return result


def _scale_cov(cov, scale):
    return scale[..., :, None] * cov * scale[..., None, :]


class _GP(nn.Module):
    """Separable RBF and equicorrelated objective kernel with optional transfer."""

    def __init__(self, x, y, sources=()):
        super().__init__()
        self.x, self.y, self.sources = x, y.flatten(), sources
        m = y.size(-1)
        self.m = m
        self.log_length = nn.Parameter(x.new_full((x.size(-1),), math.log(0.3)))
        self.log_scale = nn.Parameter(x.new_zeros(m))
        self.log_noise = nn.Parameter(x.new_full((m,), -4.0))
        self.corr = nn.Parameter(x.new_tensor(-math.log(m - 1)))
        self.weights = nn.Parameter(x.new_full((len(sources), m), 1 / max(1, len(sources))))
        # Algorithm 1, line 4. Metadata predictions stay fixed during target fitting.
        self.cache = [source.predict(x) for source in sources]
        self.source_train_projections = [
            source._projection(source.kernel(x, source.x)) for source in sources
        ]

    def objective_kernel(self):
        rho = (self.m * self.corr.sigmoid() - 1) / (self.m - 1)
        eye = torch.eye(self.m, dtype=self.x.dtype, device=self.x.device)
        return _scale_cov((1 - rho) * eye + rho, self.log_scale.exp())

    def kernel(self, x, z):
        delta = (x[..., :, None, :] - z[..., None, :, :]) / self.log_length.exp()
        spatial = (-0.5 * delta.square().sum(-1)).exp()
        blocks = spatial[..., :, None, :, None] * self.objective_kernel()[:, None, :]
        return blocks.flatten(-4, -3).flatten(-2)

    def prior(self, x, cache=None):
        """Equation 6 with signed weights per source and objective, including covariance."""
        cov = self.kernel(x, x)
        mu = x.new_zeros(cov.shape[:-1])
        for j, source in enumerate(self.sources):
            mean, variance = cache[j] if cache is not None else source.predict(x)
            w = self.weights[j].repeat(x.size(-2))
            mu = mu + w * mean
            cov = cov + _scale_cov(variance, w)
        return mu, cov

    def condition(self):
        mean, cov = self.prior(self.x, self.cache)
        noise = self.log_noise.exp().square().repeat(len(self.x))
        chol = torch.linalg.cholesky(cov + (noise + 1e-7).diag())
        residual = (self.y - mean).unsqueeze(-1)
        alpha = torch.cholesky_solve(residual, chol)
        return chol, alpha, residual

    def fit(self, steps, restarts, rng):
        """Marginal likelihood with a scaled Beta(2,2) prior on correlation."""
        initial = [p.detach().clone() for p in self.parameters()]
        best, snapshot = math.inf, None
        for restart in range(restarts):
            with torch.no_grad():
                for p, start in zip(self.parameters(), initial):
                    p.copy_(start)
                    if restart:
                        p.add_(
                            torch.randn(p.shape, generator=rng, dtype=p.dtype).to(p.device) * 0.4
                        )
            optim = torch.optim.Adam(self.parameters(), lr=0.06)
            for step in range(steps + 1):
                optim.zero_grad()
                chol, alpha, residual = self.condition()
                loss = 0.5 * (alpha * residual).sum() + chol.diag().log().sum()
                loss = loss + nn.functional.softplus(self.corr) + nn.functional.softplus(-self.corr)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite SMOG marginal likelihood")
                if loss.item() < best:
                    best = loss.item()
                    snapshot = [p.detach().clone() for p in self.parameters()]
                if step == steps:
                    break
                loss.backward()
                optim.step()
        with torch.no_grad():
            for p, value in zip(self.parameters(), snapshot):
                p.copy_(value)
            self.requires_grad_(False)
            self.chol, self.alpha, _ = self.condition()
        return self

    def _projection(self, cross):
        return torch.linalg.solve_triangular(self.chol, cross.transpose(-1, -2), upper=False)

    def predict(self, x):
        """Latent moments with arbitrary query batch dimensions."""
        # Compute only the query and query/train blocks. In particular, avoid
        # duplicating a training covariance for every qLogEHVI restart.
        cov = self.kernel(x, x)
        mean = x.new_zeros(cov.shape[:-1])
        cross = self.kernel(x, self.x)
        for j, source in enumerate(self.sources):
            query_source = source.kernel(x, source.x)
            proj = source._projection(query_source).transpose(-1, -2)
            w = self.weights[j].repeat(x.size(-2))
            mean = mean + w * (query_source @ source.alpha).squeeze(-1)
            source_cov = source.kernel(x, x) - proj @ proj.transpose(-1, -2)
            cov = cov + _scale_cov(source_cov, w)
            coupling = source.kernel(x, self.x) - proj @ self.source_train_projections[j]
            cross = cross + w[:, None] * coupling * self.weights[j].repeat(len(self.x))
        lower = self._projection(cross)
        mean = mean + (cross @ self.alpha).squeeze(-1)
        cov = cov - lower.transpose(-1, -2) @ lower
        return mean, (cov + cov.transpose(-1, -2)) / 2


class SMOG(Model):
    """Frozen target posterior for joint qLogEHVI, including input gradients."""

    def __init__(self, gp, center, scale):
        super().__init__()
        self.gp, self.center, self.scale = gp, center, scale

    @property
    def num_outputs(self):
        return self.gp.m

    @property
    def batch_shape(self):
        return torch.Size()

    def posterior(
        self, X, output_indices=None, observation_noise=False, posterior_transform=None, **kwargs
    ):
        if output_indices is not None or observation_noise is not False:
            raise NotImplementedError("SMOG exposes all latent objectives together")
        mean, cov = self.gp.predict(X)
        mean = mean.reshape(*X.shape[:-1], self.num_outputs) * self.scale + self.center
        eye = torch.eye(cov.size(-1), device=X.device, dtype=X.dtype)
        cov = _scale_cov(cov + 1e-8 * eye, self.scale.repeat(X.size(-2)))
        joint = MultitaskMultivariateNormal(mean, cov, interleaved=True)
        result = GPyTorchPosterior(joint)
        return result if posterior_transform is None else posterior_transform(result)


class SMOGTrainer:
    """Cache independent source fits until the run ends. Rebuild on resume."""

    def __init__(self, options, seed):
        self.tasks = options["meta_tasks"]
        self.steps, self.restarts = options["fit_steps"], options["fit_restarts"]
        self.seed = seed
        self.sources = []

    def __call__(self, x, max_y):
        rng = torch.Generator().manual_seed(self.seed)
        if not self.sources:
            data = [(x.new_tensor(t["unit_x"]), -x.new_tensor(t["y"])) for t in self.tasks]
            values = torch.cat([y for _, y in data])
            self.center = values.mean(0)
            scale = values.std(0, unbiased=False)
            self.scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
            for design, y in data:
                gp = _GP(design, (y - self.center) / self.scale)
                self.sources.append(gp.fit(self.steps, self.restarts, rng))
        # A separate deterministic stream makes resumed batches independent
        # of whether this process already trained the source models.
        rng.manual_seed(self.seed + len(x))
        target = _GP(x, (max_y - self.center) / self.scale, self.sources)
        target.fit(self.steps, self.restarts, rng)
        return SMOG(target, self.center, self.scale)
