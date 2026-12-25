"""Shared MOBO numerical contracts. All public objective values are minimized."""
import math
import numpy as np
import torch
from libmoon.util.constant import get_hv_ref


def initialize(solver, problem, x_init, max_fe, batch_size, ref_point):
    x = torch.as_tensor(x_init, dtype=torch.float64, device='cpu').detach().clone()
    if x.ndim != 2 or x.shape[1] != problem.n_var or len(x) < 2:
        raise ValueError('x_init must contain at least two unit-cube samples with n_var columns')
    if not torch.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError('x_init must be finite and in the unit cube')
    if not isinstance(max_fe, int) or max_fe < len(x):
        raise ValueError('MAX_FE must be an integer >= the initial sample count')
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('BATCH_SIZE must be a positive integer')
    solver.n_var, solver.n_obj = problem.n_var, problem.n_obj
    solver.x_init, solver.n_init = x, len(x)
    solver.MAX_FE, solver.BATCH_SIZE = max_fe, batch_size
    solver.max_iter = math.ceil((max_fe - len(x)) / batch_size)
    solver.problem = problem
    solver.bounds = torch.as_tensor(np.vstack((problem.lbound, problem.ubound)), dtype=x.dtype)
    if not torch.isfinite(solver.bounds).all() or not (solver.bounds[1] > solver.bounds[0]).all():
        raise ValueError('MOBO needs finite, nonempty bounds')
    ref = get_hv_ref(problem.problem_name, problem.n_obj) if ref_point is None else np.asarray(ref_point, dtype=float)
    if ref.shape != (problem.n_obj,) or not np.isfinite(ref).all():
        raise ValueError('ref_point must be finite and match n_obj')
    solver.hv_ref = ref.copy()
    solver.x, solver.y = None, None


def normalize_objectives(y):
    low, high = y.amin(dim=0), y.amax(dim=0)
    span = high - low
    return (y - low) / torch.where(span > 0, span, torch.ones_like(span))


def expected_improvement(mean, std, incumbent):
    """Independent Gaussian marginal EI, with deterministic zero-variance limit."""
    if (std < 0).any():
        raise ValueError('Standard deviations cannot be negative')
    delta = incumbent - mean
    safe_std = std.clamp_min(torch.finfo(std.dtype).tiny)
    tau = delta / safe_std
    cdf = torch.special.ndtr(tau)
    pdf = torch.exp(-0.5 * tau.square()) / math.sqrt(2 * math.pi)
    ei = (delta * cdf + std * pdf).clamp_min(0)
    ei = torch.where(std > 0, ei, delta.clamp_min(0))
    return ei, cdf, pdf


def directional_ei_gradient(mean, std, incumbent, mean_grad, std_grad):
    """Chain rule for prod_i EI_i: each derivative uses all OTHER EI factors."""
    ei, cdf, pdf = expected_improvement(mean, std, incumbent)
    factors = torch.stack([torch.cat((ei[:, :j], ei[:, j+1:]), dim=1).prod(dim=1)
                           for j in range(ei.shape[1])], dim=1)
    grad = factors.unsqueeze(-1) * (-cdf.unsqueeze(-1) * mean_grad + pdf.unsqueeze(-1) * std_grad)
    return grad.sum(dim=1)


def greedy_ei_batch(eids, batch_size):
    if batch_size > len(eids):
        raise ValueError('Candidate pool must contain at least BATCH_SIZE candidates')
    selected, beta = [], torch.zeros_like(eids[0])
    for _ in range(batch_size):
        residual = (eids - beta).clamp_min(0)
        scores = residual.sum(dim=1)
        scores[selected] = -torch.inf
        index = int(scores.argmax())
        selected.append(index)
        beta = torch.maximum(beta, eids[index])
    return selected
