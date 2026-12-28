"""Many-objective loss functions from Lin et al., Few for Many (ICLR 2025).

Independent implementation. The "code" protocol follows the draw order and
losses of https://github.com/Xi-L/STCH-Set/blob/945dafadde98c38c0fd6f6ab977bc212ae799f19/problem.py
The "paper" regression protocol follows Appendix B of arXiv:2405.19650.
"""

import math
from numbers import Real

import numpy as np
import torch

from .synthetic.mop import BaseMOP


def _positive(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class _ResidualProblem(BaseMOP):
    """One fixed instance per seed. Each observation defines one objective."""

    def __init__(self, n_var, n_dim, n_obj, seed, protocol, *, n_hidden=None):
        if type(n_obj) is not int or n_obj < 3:
            raise ValueError("STCH-Set requires n_obj >= 3")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an integer in [0, 2**64)")
        if protocol not in ("code", "paper"):
            raise ValueError("protocol must be 'code' or 'paper'")
        if n_var is not None:
            _positive("n_var", n_var)
        if n_dim is None:
            n_dim = 10 if n_var is None else n_var
            if n_hidden is not None and n_var is not None:
                n_dim = (n_var - 1) // n_hidden - 2
        self.n_dim = _positive("n_dim", n_dim)
        width = n_dim if n_hidden is None else n_hidden * (n_dim + 2) + 1
        if n_var is not None and n_var != width:
            raise ValueError(f"Expected n_var={width} for the specified model dimensions")
        super().__init__(width, n_obj)
        self.protocol = protocol
        self.seed = seed
        # Match the reference CPU float32 samples without resetting global RNGs.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self._sample(generator=generator, device="cpu", dtype=torch.float32)

    def _predict(self, x, features):
        return (features @ x.T).T

    def evaluate(self, x):
        numpy_input = isinstance(x, np.ndarray)
        if numpy_input:
            if x.dtype.kind not in "iuf":
                raise TypeError("Expected a real NumPy array")
            x = torch.as_tensor(np.ascontiguousarray(x))
        if not isinstance(x, torch.Tensor) or x.is_complex():
            raise TypeError("Expected a real tensor or NumPy array")
        if x.ndim not in (1, 2) or x.shape[-1] != self.n_var:
            raise ValueError(f"Expected a decision vector or matrix with {self.n_var} columns")
        if not x.is_floating_point():
            x = x.double()
        x = torch.atleast_2d(x)
        losses = (self._predict(x, self.features.to(x)) - self.targets.to(x)).square()
        if self.protocol == "paper" and self.problem_name != "QUADRATIC_FUNC":
            losses = 0.5 * (losses + 0.01 * x.square().sum(dim=1, keepdim=True))
        return losses.numpy() if numpy_input else losses

    def get_pf(self, n_points=100, *, seed=0):
        raise NotImplementedError("STCH-Set instances have no supplied reference front")


class QuadraticFunc(_ResidualProblem):
    """Independent convex objectives (a_i^T x - b_i)^2."""

    problem_name = "QUADRATIC_FUNC"

    def __init__(self, n_var=None, *, n_dim=None, n_obj=128, seed=0, protocol="code"):
        super().__init__(n_var, n_dim, n_obj, seed, protocol)

    def _sample(self, **rng):
        self.features = 2 * torch.rand(self.n_obj, self.n_dim, **rng) - 1
        self.targets = 4 * torch.rand(self.n_obj, **rng) - 2


class _Mixture(_ResidualProblem):
    def __init__(self, n_var, n_dim, n_obj, n_center, sigma, seed, protocol, *, n_hidden=None):
        self.n_center = _positive("n_center", n_center)
        if isinstance(sigma, bool) or not isinstance(sigma, Real) or not math.isfinite(sigma) or sigma < 0:
            raise ValueError("sigma must be finite and nonnegative")
        self.sigma = float(sigma)
        super().__init__(n_var, n_dim, n_obj, seed, protocol, n_hidden=n_hidden)

    def _sample(self, **rng):
        self.x_center, self.features = self._design(**rng)
        if self.protocol == "code":
            self.labels = torch.arange(self.n_obj, device="cpu") % self.n_center
        else:
            self.labels = torch.randint(self.n_center, (self.n_obj,), device="cpu", generator=rng["generator"])
        signal = self._signal(self.x_center[self.labels])
        self.targets = signal + self.sigma * torch.randn(self.n_obj, **rng)


class MixedLinearRegression(_Mixture):
    """Noisy linear regression with a mixture of ground-truth weight vectors."""

    problem_name = "MIXED_LINEAR_REGRESSION"

    def __init__(self, n_var=None, *, n_dim=None, n_obj=1000, n_center=5,
                 sigma=0.1, seed=0, protocol="code"):
        super().__init__(n_var, n_dim, n_obj, n_center, sigma, seed, protocol)

    def _design(self, **rng):
        if self.protocol == "paper":
            return (torch.randn(self.n_center, self.n_dim, **rng),
                    torch.randn(self.n_obj, self.n_dim, **rng))
        return (4 * torch.rand(self.n_center, self.n_dim, **rng) - 2,
                2 * torch.rand(self.n_obj, self.n_dim, **rng) - 1)

    def _signal(self, centers):
        return (centers * self.features).sum(dim=1)


class MixedNonlinearRegression(_Mixture):
    """One-hidden-layer ReLU networks with flat parameters ordered W, p, q, o."""

    problem_name = "MIXED_NONLINEAR_REGRESSION"

    def __init__(self, n_var=None, *, n_dim=None, n_obj=1000, n_center=5,
                 n_hidden=10, sigma=0.1, seed=0, protocol="code"):
        self.n_hidden = _positive("n_hidden", n_hidden)
        super().__init__(n_var, n_dim, n_obj, n_center, sigma, seed, protocol, n_hidden=n_hidden)

    @property
    def _shapes(self):
        h = self.n_hidden
        return ((h, self.n_dim), (h,), (h,), (1,))

    def _design(self, **rng):
        parts = [torch.randn(self.n_center, *shape, **rng) for shape in self._shapes]
        return self.pack(parts), torch.randn(self.n_obj, self.n_dim, **rng)

    def pack(self, parts):
        """Flatten a batch of (W, p, q, o) tensors without detaching gradients."""
        if len(parts) != 4 or not all(isinstance(t, torch.Tensor) for t in parts):
            raise ValueError("Expected four batched tensors (W, p, q, o)")
        if any(t.ndim < 2 or t.shape[1:] != s or t.shape[0] != parts[0].shape[0]
               for t, s in zip(parts, self._shapes)):
            raise ValueError(f"Expected common batch size and parameter shapes {self._shapes}")
        return torch.cat([t.flatten(1) for t in parts], dim=1)

    def unpack(self, x):
        """Split a flat batch into W, p, q, o, preserving the batch axis."""
        if x.ndim != 2 or x.shape[1] != self.n_var:
            raise ValueError(f"Expected a matrix with {self.n_var} columns")
        w, p, q, o = x.split([math.prod(s) for s in self._shapes], dim=1)
        return w.reshape(len(x), self.n_hidden, self.n_dim), p, q, o

    def _signal(self, centers):
        # Evaluate only the assigned teacher for each observation.
        w, p, q, o = self.unpack(centers)
        hidden = (w @ self.features.unsqueeze(-1)).squeeze(-1) + q
        return (p * hidden.relu()).sum(dim=1) + o[:, 0]

    def _predict(self, x, features):
        w, p, q, o = self.unpack(x)
        hidden = w @ features.T + q.unsqueeze(-1)
        return (p.unsqueeze(-1) * hidden.relu()).sum(dim=1) + o

    def evaluate(self, x):
        if isinstance(x, (tuple, list, torch.nn.ParameterList)):
            x = self.pack(x)
        return super().evaluate(x)


STCH_PROBLEMS = {cls.problem_name: cls for cls in (
    QuadraticFunc, MixedLinearRegression, MixedNonlinearRegression,
)}
