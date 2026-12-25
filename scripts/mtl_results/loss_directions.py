"""Two-objective directions for a batch of independent networks."""

import numpy as np
import torch

from libmoon.solver.gradient.methods.moosvgd_solver import kernel_functional_rbf
from scripts.vlmop2_psl.directions import epo, pmgda


def gram_rows(jac):
    # Lift the two gradients to two coordinates with the same Gram matrix.
    j = jac.double()
    gram = (j @ j.transpose(1, 2)).cpu().numpy()
    values, vectors = np.linalg.eigh(gram)
    return torch.from_numpy(vectors * np.sqrt(values.clip(min=0))[:, None, :])


def pmtl_alpha(jac, loss, rays, warmup):
    """Solve the 2-D ParetoMTL subproblem by projecting onto candidate segments.

    Active sector constraints have positive inner product with the loss.
    Their convex hull with the objective unit vectors excludes the origin in
    coefficient space. A minimum is on an edge, also for a rank-deficient
    gradient map where one can move along a null direction to the boundary.
    """
    j = gram_rows(jac).numpy()
    y, p = loss.cpu().numpy(), rays.cpu().numpy()
    p = p / np.linalg.norm(p, axis=1, keepdims=True)
    delta = p[None, :, :] - p[:, None, :]
    active = (delta * y[:, None]).sum(-1) > 0
    if not warmup:
        delta = np.concatenate((np.tile(np.eye(2), (len(y), 1, 1)), delta), axis=1)
        active = np.concatenate((np.ones_like(y, dtype=bool), active), axis=1)
    a, b = np.triu_indices(delta.shape[1])
    u = delta[:, a]
    v = delta[:, b] - u
    g, h = u @ j, v @ j
    den = (h * h).sum(-1)
    t = np.divide(-(g * h).sum(-1), den, out=np.zeros_like(den), where=den > 0).clip(0, 1)
    cost = ((g + t[:, :, None] * h) ** 2).sum(-1)
    cost[~(active[:, a] & active[:, b])] = np.inf
    idx = np.arange(len(y)), cost.argmin(1)
    alpha = u[idx] + t[idx][:, None] * v[idx]
    alpha[~active.any(1)] = 0
    return torch.as_tensor(alpha, device=loss.device, dtype=loss.dtype)


def mgda_alpha(jac):
    """Vectorized minimum-norm convex combination for two gradients."""
    first, second = jac.double().unbind(1)
    delta = first - second
    den = delta.square().sum(1)
    t = torch.where(den == 0, 1., -(second * delta).sum(1) / den).clamp(0., 1.)
    return torch.stack((t, 1 - t), 1).to(jac)


def direction(method, jac, loss, rays, shared_size, warmup, *, pmgda_params=None):
    """Use only shared parameters for weights, full parameters for transport."""
    shared = jac[:, :, :shared_size]
    if method == "svgd":
        # Same transport and half-kernel derivative as get_svgd_gradient.
        points = loss.requires_grad_()
        kernel = kernel_functional_rbf(points)
        derivative = torch.autograd.grad(kernel.sum(), points)[0]
        base = (mgda_alpha(jac).unsqueeze(-1) * jac).sum(1)
        return (kernel.detach() @ base + .5 * (derivative.unsqueeze(-1) * jac).sum(1)) / len(loss)
    if method == "epo":
        # Reuse the two-objective LP interval solver on the compressed gradients.
        alpha, _ = epo(gram_rows(shared), loss.cpu().double().clamp_min(1.e-12), rays.cpu().double())
        alpha = alpha.to(loss)
    elif method == "pmgda":
        # Both PMGDA subproblems depend on the two shared gradients only
        # through their inner products. Apply the coefficients to the original
        # full Jacobian so each private head gets its own weighted gradient.
        if pmgda_params is None:
            raise ValueError("PMGDA needs (h_tol, sigma)")
        tol, sigma = pmgda_params
        if not 0 <= tol < float("inf") or not 0 < sigma <= 1:
            raise ValueError("Invalid PMGDA tolerance or sigma")
        alpha, _ = pmgda(gram_rows(shared), loss.cpu().double(), rays.cpu().double(), tol, sigma)
        alpha = alpha.to(loss)
    elif method == "pmtl":
        alpha = pmtl_alpha(shared, loss, rays, warmup)
    elif method == "mgda":
        alpha = mgda_alpha(shared)
    else:
        raise ValueError(method)
    return (alpha.unsqueeze(-1) * jac).sum(1)
