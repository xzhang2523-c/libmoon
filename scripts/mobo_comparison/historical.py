"""Compatibility mode for the original LibMOON PSL-DirHV-EI training update.

The historical implementation uses its *own* EI factor on each objective
derivative. Keep that convention isolated here. The library's product-rule
gradient remains unchanged. Acquisition scoring is inherited in both cases.
"""

import torch
from botorch.utils.sampling import sample_simplex

from libmoon.solver.mobo.methods.base_psl_model import ParetoSetModel
from libmoon.solver.mobo.methods.numerics import expected_improvement
from libmoon.solver.mobo.methods.psldirhvei_solver import PSLDirHVEISolver


def upstream_gradient(mean, std, incumbent, mean_grad, std_grad):
    """Gradient of half the sum of squared marginal EIs, for historical comparison."""
    ei, cdf, pdf = expected_improvement(mean, std, incumbent)
    return ((ei * pdf).unsqueeze(-1) * std_grad - (ei * cdf).unsqueeze(-1) * mean_grad).sum(1)


class UpstreamUpdate(PSLDirHVEISolver):
    def _train_psl(self):
        self.psmodel = ParetoSetModel(self.n_var, self.n_obj).double()
        optimizer = torch.optim.Adam(self.psmodel.parameters(), lr=1e-3)
        axes = torch.eye(self.n_obj, dtype=torch.float64)
        for _ in range(self.n_steps):
            samples = sample_simplex(d=self.n_obj, n=self.n_pref_update - self.n_obj)
            directions = torch.cat([samples.double(), axes]).clamp_min(1e-6)
            incumbent, _ = self._get_xis(directions)
            x = self.psmodel(directions)
            pred = self.gps.evaluate(x.detach().numpy(), cal_std=True, cal_grad=True)
            mean, std, dm, ds = (torch.from_numpy(pred[k]) for k in ("F", "S", "dF", "dS"))
            grad = upstream_gradient(mean, std, incumbent, dm, ds)
            optimizer.zero_grad()
            x.backward(-grad)
            optimizer.step()
