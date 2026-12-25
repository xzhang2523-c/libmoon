"""Two-objective CPU training with batched solutions to the core LPs and tangent QP.
The training loop is specific to VLMOP2. The two-objective direction helpers also
work with independent MTL rows. All returned alphas are detached.
"""

import numpy as np
import torch

from libmoon.solver.gradient.methods.epo_solver import EPOCore
from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore, ray_components
from libmoon.util.ray_boundary import ray_band_state


def inner(a, b):
    return np.einsum("...i,...i->...", a, b)


def epo(j, y, p):
    # In two objectives the simplex is alpha=(t,1-t). Each LP inequality
    # is a lower or upper bound on t. The linear objective picks one endpoint.
    g = j.numpy().astype(float)
    gram = g @ g.transpose(0, 2, 1)
    if not torch.isfinite(p).all() or not (p > 0).all():
        raise ValueError("EPO requires strictly positive finite preferences")
    r = (1 / p.numpy()).astype(float)  # EPOCore inverts the represented ray
    v = y.numpy().astype(float) * r
    if not ((v > 0).all() and np.isfinite(v).all()):
        raise ValueError("EPO requires strictly positive finite weighted losses")
    q = v / v.sum(1, keepdims=True)
    gap = inner(q, np.log(2 * q))
    z = np.log(v[:, 0] / v[:, 1])
    a = np.column_stack((q[:, 1] * z, -q[:, 0] * z)) * r
    ca = (gram @ a[:, :, None])[:, :, 0]
    bal = gap > 1.0e-4
    active = (ca > 0).any(1) & bal
    largest = v == v.max(axis=1, keepdims=True)
    masked = active[:, None] & (ca > 0) & ~largest
    bound = np.where(active[:, None] & ~largest & ~masked, ca, 0.0)
    rows = np.where(masked[:, :, None], 0.0, gram)
    A = np.concatenate((rows, np.where(bal[:, None], 0.0, ca)[:, None, :]), axis=1)
    b = np.column_stack((bound, np.where(bal, 0.0, np.minimum(ca.max(1), 0.0))))
    slope = A[:, :, 0] - A[:, :, 1]
    value = np.divide(b - A[:, :, 1], slope, out=np.zeros_like(b), where=slope != 0)
    lo = np.maximum(0.0, np.where(slope > 0, value, 0.0).max(1))
    hi = np.minimum(1.0, np.where(slope < 0, value, 1.0).min(1))
    cost = np.where(bal[:, None], ca, gram.sum(1))
    t = np.where(cost[:, 0] > cost[:, 1], hi, lo)
    alpha = np.column_stack([t, 1.0 - t])
    if (lo > hi + 1e-8).any() or not np.isfinite(alpha).all():
        raise ArithmeticError("Infeasible EPO interval")
    residual = inner(A, alpha[:, None, :]) - b
    if (residual < -1.0e-8 * (1.0 + abs(b) + abs(A).max(2))).any():
        raise ArithmeticError("EPO LP constraint violation")
    return torch.from_numpy(alpha).to(y.dtype), bal


def solve(net):
    if net.n_obj != 2 or net.problem.problem_name != "VLMOP2" or net.device.type != "cpu":
        raise ValueError("Batched directions support only two-objective VLMOP2 on CPU")
    is_epo = net.solver_name == "epo"
    if not is_epo and net.solver_name != "pmgda":
        raise ValueError("Expected epo or pmgda")
    if not is_epo:
        core = PMGDACore(net.n_var, torch.tensor([[0.5, 0.5]]))
    stats = dict(
        batches=0,
        examples=0,
        branch="balance" if is_epo else "prediction",
        count=0,
        reference_checks=0,
        max_abs_direction_error=0.0,
        max_abs_weight_error=0.0,
    )
    if not is_epo:
        stats.update(h_tol=core.h_eps, sigma=core.sigma)
    losses = []
    for epoch in range(1, net.epoch + 1):
        p = torch.Tensor(np.random.dirichlet(np.ones(2), net.batch_size))
        x = net.model(p)
        f = net.problem.evaluate(x)
        y = f.detach()
        # Independent decisions across a batch. Differentiating the column sums
        # therefore extracts precisely the diagonal blocks of the full Jacobian.
        xx = x.detach().requires_grad_(True)
        ff = net.problem.evaluate(xx)
        j = torch.stack(
            [torch.autograd.grad(ff[:, k].sum(), xx, retain_graph=k == 0)[0] for k in range(2)],
            dim=1,
        )
        alpha, branch = epo(j, y, p) if is_epo else pmgda(j, y, p, core.h_eps, core.sigma)
        stats["count"] += int(branch.sum())
        stats["examples"] += len(y)
        stats["batches"] += 1
        if epoch in (1, 100, 1000, 2000, net.epoch):
            check_core(j, y, p, alpha, branch, is_epo, stats)
        loss = torch.mean(alpha * f)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite PSL loss")
        losses.append(loss.item())
        net.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.model.parameters(), 1)
        net.optimizer.step()
    return net.model, losses, stats


def check_core(j, y, p, a, branch, is_epo, stats):
    # Compare the training direction with the repository's unbatched solvers.
    ids = np.unique(np.r_[np.arange(4), np.where(branch)[0][:4], np.where(~branch)[0][:4]])
    oracle = (EPOCore if is_epo else PMGDACore)(n_var=j.size(2), prefs=p[ids])
    expected = torch.stack([oracle.get_alpha(j[i], y[i], k) for k, i in enumerate(ids)])
    grad = (expected[:, :, None] * j[ids]).sum(1)
    cand = (a[ids, :, None] * j[ids]).sum(1)
    err = (grad - cand).abs().max().item()
    stats["reference_checks"] += len(ids)
    stats["max_abs_direction_error"] = max(stats["max_abs_direction_error"], err)
    stats["max_abs_weight_error"] = max(
        stats["max_abs_weight_error"], (a[ids] - expected).abs().max().item()
    )
    torch.testing.assert_close(cand, grad, rtol=2e-5, atol=2e-6)


def tangent(j, c):
    # Original two-row tangent projection followed by the minimum-norm
    # convex combination of the two projected gradients.
    x = j.numpy().astype(float)
    x /= np.maximum(abs(x).max((1, 2), keepdims=True), 1.0e-300)
    h = c.numpy().astype(float)
    h /= np.maximum(abs(h).max(1, keepdims=True), 1.0e-300)
    g = inner(h[:, None, :], x.transpose(0, 2, 1))
    n = np.linalg.norm(g, axis=1)
    safe = np.where(n == 0, 1.0, n)
    u = g / safe[:, None]
    proj = x - inner(x, u[:, None, :])[:, :, None] * u[:, None, :]
    d = proj[:, 0] - proj[:, 1]
    den = inner(d, d)
    w = np.divide(-inner(proj[:, 1], d), den, out=np.full(len(den), 0.5), where=den > 0).clip(0, 1)
    mu = np.column_stack([w, 1 - w])
    out = mu - (inner((mu[:, :, None] * x).sum(1), u) / safe)[:, None] * h
    np.testing.assert_allclose(
        (out[:, :, None] * x).sum(1), (mu[:, :, None] * proj).sum(1), atol=1.0e-9, rtol=1.0e-7
    )
    return torch.from_numpy(out).to(j.dtype)


def correct(j, c, sigma):
    # For the correction LP, let w weight the three unit gradients.
    # Maximize min(P[0]w, P[1]w) with w in the triangle cut by P[2]w >= s.
    # A maximum is at a vertex of either half split by P[0]w=P[1]w.
    gh = (c[:, None, :] @ j).squeeze(1)
    g = torch.cat([j, gh[:, None, :]], 1)
    norms = torch.linalg.vector_norm(g, dim=2)
    if (norms[:, 2] <= 0).any():
        raise ArithmeticError("zero gradient outside the constraint band")
    safe = torch.where(norms > 0, norms, torch.ones_like(norms))
    unit = g / safe[:, :, None]
    P = g.numpy().astype(float) @ unit.numpy().astype(float).transpose(0, 2, 1)
    s = sigma * norms[:, 2].numpy().astype(float)
    # Each of the five lines is represented in homogeneous barycentric
    # coordinates. Pairwise intersections include all required vertices.
    basis = np.broadcast_to(np.eye(3), (len(j), 3, 3))
    planes = np.concatenate(
        [basis, (P[:, 2] - s[:, None])[:, None, :], (P[:, 0] - P[:, 1])[:, None, :]], 1
    )
    a, b = np.triu_indices(5, 1)
    v = np.cross(planes[:, a], planes[:, b])
    den = v.sum(2)
    w = np.divide(v, den[:, :, None], where=den[:, :, None] != 0, out=np.zeros_like(v))
    valid = (
        (den != 0)
        & (w.min(2) >= -1.0e-10)
        & (inner(w, P[:, 2, None, :]) >= s[:, None] * (1.0 - 1.0e-10))
    )
    if not valid.any(1).all():
        raise ArithmeticError("empty correction region")
    obj = np.minimum(inner(w, P[:, 0, None, :]), inner(w, P[:, 1, None, :]))
    idx = np.where(valid, obj, -np.inf).argmax(1)
    best = w[np.arange(len(j)), idx].clip(0, 1)
    best /= best.sum(1, keepdims=True)
    weights = torch.from_numpy(best).to(j.dtype)
    scale = weights * torch.where(norms > 0, 1.0 / safe, torch.zeros_like(norms))
    alpha = scale[:, :2] + scale[:, 2:] * c
    direction = (alpha[:, :, None] * j).sum(1)
    target = (weights[:, :, None] * unit).sum(1)
    if (direction - target).abs().max() > 2.0e-6:
        raise ArithmeticError("unstable correction coefficients")
    return alpha


def pmgda(j, y, p, tol, sigma):
    f = y.detach().requires_grad_(True)
    _, h = ray_components(f, p)
    c = torch.autograd.grad(h.sum(), f)[0]
    dist = h.detach().numpy()
    inside = dist <= tol
    for i in np.flatnonzero(abs(dist - tol) <= 64 * np.finfo(dist.dtype).eps):
        _, inside[i], _ = ray_band_state(y[i], p[i], tol, float(dist[i]))
    result = torch.empty_like(y)
    if inside.any():
        result[inside] = tangent(j[inside], c[inside])
    if not inside.all():
        result[~inside] = correct(j[~inside], c[~inside], sigma)
    return result, inside
