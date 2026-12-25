"""SVH-PSL for expensive minimization with GP lower confidence bounds."""

import math

import numpy as np
import torch

from libmoon.solver.mobo.methods.base_psl_model import ParetoSetModel
from libmoon.solver.mobo.methods.pslmobo_solver import PSLMOBOSolver

from .svh import svh_loss


class SVHPSLSolver(PSLMOBOSolver):
    """AAAI 2025 Algorithm 1 using LibMOON's Gaussian processes and greedy HVI.

    x_init is in the unit cube. The returned observations and predict() are
    expressed in physical coordinates. A budget equal to len(x_init) records
    the initial design only, without fitting a hypernetwork.
    """

    def __init__(
        self,
        problem,
        x_init,
        MAX_FE,
        BATCH_SIZE,
        *,
        seed=0,
        alpha=0.1,
        local_kernel=True,
        lr=1e-3,
        **kwargs,
    ):
        super().__init__(problem, x_init, MAX_FE, BATCH_SIZE, **kwargs)
        if not math.isfinite(alpha) or alpha < 0 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("Require finite alpha >= 0 and lr > 0")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be a nonnegative 32-bit integer")
        if any(type(n) is not int for n in (self.n_pref_update, self.n_candidate, self.n_steps)):
            raise ValueError("Training and candidate counts must be integers")
        self.solver_name = "svh_psl"
        self.alpha, self.local_kernel, self.lr, self.seed = alpha, local_kernel, lr, seed
        self.psmodel = None

    def solve(self):
        self.psmodel = None
        self.training_losses = []
        # The underlying GP fit and simplex sampler consume global random streams.
        state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                np.random.seed(self.seed)
                torch.random.default_generator.manual_seed(self.seed)
                result = super().solve()
        finally:
            np.random.set_state(state)
        result["training_losses"] = np.asarray(self.training_losses)
        return result

    def _train_psl(self):
        self.psmodel = ParetoSetModel(self.n_var, self.n_obj).double()
        optimizer = torch.optim.Adam(self.psmodel.parameters(), lr=self.lr)
        prior = torch.distributions.Dirichlet(torch.ones(self.n_obj, dtype=torch.double))
        losses = []
        for _ in range(self.n_steps):
            preferences = prior.sample((self.n_pref_update,))
            designs = self.psmodel(preferences)
            pred = self.gps.evaluate(designs.detach().numpy(), cal_std=True, cal_grad=True)
            lcb = torch.from_numpy(pred["F"] - self.coef_lcb * pred["S"])
            jac = torch.from_numpy(pred["dF"] - self.coef_lcb * pred["dS"])
            if not torch.isfinite(jac).all():
                raise FloatingPointError("Nonfinite GP derivatives")
            # The NumPy GP supplies an exact first derivative. Attach it to the
            # hypernetwork graph so both the scalarization and kernel receive it.
            scores = lcb + torch.einsum("kmd,kd->km", jac, designs - designs.detach())
            loss = svh_loss(scores, preferences, self.z, alpha=self.alpha, local=self.local_kernel)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.psmodel.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        self.training_losses.append(losses)

    @torch.no_grad()
    def predict(self, preferences):
        """Return bounded decisions for new preference rows, without oracle calls."""
        if self.psmodel is None:
            raise RuntimeError("Run solve with at least one acquisition before predict")
        prefs = torch.as_tensor(preferences, dtype=torch.double, device="cpu")
        if (
            prefs.ndim != 2
            or len(prefs) == 0
            or prefs.shape[1] != self.n_obj
            or not torch.isfinite(prefs).all()
            or (prefs < 0).any()
        ):
            raise ValueError("Invalid preference matrix")
        mass = prefs.sum(1, keepdim=True)
        if (mass <= 0).any() or not torch.isfinite(mass).all():
            raise ValueError("Each preference needs finite positive mass")
        unit = self.psmodel(prefs / mass)
        return (self.bounds[0] + unit * (self.bounds[1] - self.bounds[0])).numpy()
