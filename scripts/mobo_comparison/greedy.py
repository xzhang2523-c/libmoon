"""Exact planar HV improvement for the inherited PSL-MOBO greedy selector."""

import numpy as np
import torch
from botorch.utils.sampling import sample_simplex

from libmoon.solver.mobo.methods.pslmobo_solver import PSLMOBOSolver


def greedy_indices(front, candidates, count):
    """Greedily maximize HV of the union, using the solver's own acquisition reference."""
    front = np.asarray(front, dtype=float)
    candidates = np.asarray(candidates, dtype=float)
    if front.shape[1:] != (2,) or candidates.shape[1:] != (2,) or not 0 < count <= len(candidates):
        raise ValueError("Expected two objectives and a feasible batch size")
    all_points = np.concatenate([front, candidates])
    if not np.isfinite(all_points).all():
        raise ValueError("Nonfinite predicted objectives")
    rx, ry = all_points.max(axis=0)
    chosen = []
    for _ in range(count):
        # Split the uncovered region into vertical strips. Its upper edge is
        # the running minimum y of incumbents already passed from left to right.
        ordered = front[np.argsort(front[:, 0])]
        edges = np.r_[all_points[:, 0].min(), ordered[:, 0], rx]
        ceiling = np.minimum.accumulate(np.r_[ry, ordered[:, 1]])
        width = (edges[1:] - np.maximum(edges[:-1], candidates[:, :1])).clip(min=0)
        height = (ceiling - candidates[:, 1:]).clip(min=0)
        gains = (width * height).sum(axis=1)
        gains[chosen] = -np.inf
        chosen.append(int(gains.argmax()))
        front = np.vstack([front, candidates[chosen[-1]]])
    return chosen


class PlanarPSLMOBO(PSLMOBOSolver):
    """Keep the original sampling, LCB and training. Vectorize 2-D greedy selection."""

    @torch.no_grad()
    def _batch_selection(self, batch_size):
        self.psmodel.eval()
        pref = sample_simplex(d=2, n=self.n_candidate).double().clamp_min(1e-6)
        x = self.psmodel(pref).double()
        pred = self.gps.evaluate(x.cpu().numpy(), cal_std=True, cal_grad=False)
        lcb = pred["F"] - self.coef_lcb * pred["S"]
        return x[greedy_indices(self.train_y_nds.cpu().numpy(), lcb, batch_size)]
