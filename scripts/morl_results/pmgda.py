"""Two-objective PMGDA in return-maximization coordinates (Eqs. 8, 14, 15)."""
import numpy as np
import torch

from . import CANDIDATES, ENDPOINTS, RAYS, TASKS, VALIDATION_SEEDS, VALIDATION_UPDATES, BATCH, EVALUATIONS

# Apply the library's 0.01 ray tolerance relative to the current return norm.
REL_TOL = 0.01
PAIR = np.triu_indices(5, 1)


def direction(gram, returns, ray, sigma):
    """Return coefficients of the two raw ascent gradients, before PPO clipping."""
    if not 0 < sigma <= 1:
        raise ValueError("Invalid PMGDA sigma")
    g = np.asarray(gram, dtype=float)
    r, w = np.asarray(returns, dtype=float), np.asarray(ray, dtype=float)
    if g.shape != (2, 2) or not np.isfinite(g).all() or not np.isfinite(r).all():
        raise ValueError("Invalid policy gradient or return")
    u = w / np.linalg.norm(w)
    c = np.array([-u[1], u[0]])
    residual = c @ r
    if residual < 0:
        c = -c
    h = abs(residual)
    if u @ r < 0:
        # The closest point on the positive ray is its origin.
        h = np.linalg.norm(r)
        c = r / h
    norm2 = max(0., c @ g @ c)
    if h <= REL_TOL * np.linalg.norm(r):
        # Project each gradient onto the tangent, then minimize the norm
        # of the convex combination of those two projected gradients.
        proj = np.eye(2)
        if norm2 > 0:
            proj -= np.outer(g @ c, c) / norm2
        q = proj @ g @ proj.T
        den = q[0, 0] + q[1, 1] - 2 * q[0, 1]
        t = np.clip((q[1, 1] - q[0, 1]) / den, 0., 1.) if den > 0 else 0.5
        return np.array([t, 1-t]) @ proj, None
    if norm2 <= 0:
        raise ArithmeticError("No preference gradient outside the ray band")

    # Maximize the smaller objective gain on the convex hull of normalized
    # g1, g2 and -grad h. In these coordinates the third constraint is
    # -grad h . v / ||grad h|| >= sigma. Enumerate all vertices after cutting
    # the simplex by that halfspace and by the equal-gain line.
    norms = np.sqrt(np.maximum([g[0, 0], g[1, 1], norm2], 0))
    basis = np.vstack((np.eye(2), -c)) / np.where(norms > 0, norms, 1.)[:, None]
    gains = g @ basis.T
    decrease = -c @ gains / norms[2]
    lines = np.vstack((np.eye(3), decrease - sigma, gains[0] - gains[1]))
    a, b = PAIR
    vertices = np.cross(lines[a], lines[b])
    den = vertices.sum(axis=1, keepdims=True)
    vertices /= np.where(den != 0, den, 1.)
    ok = ((den[:, 0] != 0) & (vertices.min(axis=1) >= -1e-10)
          & (vertices @ decrease >= sigma - 1e-10))
    if not ok.any():
        raise ArithmeticError("No feasible PMGDA correction")
    vertices = vertices[ok]
    mu = vertices[(vertices @ gains.T).min(axis=1).argmax()].clip(min=0.)
    mu /= mu.sum()
    alpha = mu @ basis
    achieved = float(-c @ g @ alpha / norms[2])
    if achieved < sigma - 1e-8 or not np.isfinite(achieved):
        raise ArithmeticError("Eq. 14 failed")
    return alpha, achieved


def actor_advantage(model, observations, latent, gae, scales, returns, ray, sigma):
    """Estimate both PPO gradients at the rollout policy. Exclude the critic."""
    from .train import log_density

    x, z = observations.flatten(0, 1), latent.flatten(0, 1)
    # Undo running critic scales so the chain rule uses raw return units.
    raw = gae.reshape(-1, 2) * gae.new_tensor(scales)
    raw = raw - raw.mean(dim=0)
    params = [*model.actor.parameters(), model.log_std]
    lp = log_density(model, x, z)
    proxy = ((lp - lp.detach()).exp()[:, None] * raw).mean(0)
    gradients = []
    for i in range(2):
        pieces = torch.autograd.grad(proxy[i], params, retain_graph=(i == 0))
        gradients.append(torch.cat([p.flatten() for p in pieces]))
    j = torch.stack(gradients).double()
    gram = (j @ j.T).detach().cpu().numpy()
    alpha, achieved = direction(gram, returns, ray, sigma)
    mixed = raw @ raw.new_tensor(alpha)
    return mixed.reshape(*gae.shape[:-1], 1), achieved


def score(task, ray, pair):
    """Reward-oriented PBI with the paper's penalty 8, normalized per task."""
    u = np.array(RAYS[task][ray])
    u /= np.linalg.norm(u)
    scale = np.linalg.norm(ENDPOINTS[task], axis=1).max()
    return float((u @ pair - 8 * abs(u[0]*pair[1] - u[1]*pair[0])) / scale)


def select(rows):
    values = {}
    for row in rows:
        task, ray, seed, sigma = (row[k] for k in ("task", "ray", "seed", "sigma"))
        key = sigma, task, ray, seed
        updates = [e["update"] for e in row["evaluations"]]
        if (key in values or row["steps"] != VALIDATION_UPDATES * BATCH
                or updates != list(range(VALIDATION_UPDATES - EVALUATIONS + 1, VALIDATION_UPDATES + 1))
                or not np.allclose(row["weights"], RAYS[task][ray], rtol=0, atol=1e-14)):
            raise ValueError(f"Invalid validation record {key}")
        pair = np.mean([e["returns"] for e in row["evaluations"]], axis=0)
        if pair.shape != (2,) or not np.isfinite(pair).all():
            raise ValueError("Invalid validation returns")
        values[key] = score(task, ray, pair)
    keys = {(s, t, i, seed) for s in CANDIDATES for t in TASKS
            for i in range(len(RAYS[t])) for seed in VALIDATION_SEEDS}
    if set(values) != keys:
        raise ValueError("Expected all held-out sigma runs")
    results = {}
    for s in CANDIDATES:
        scores = [float(np.mean([values[s, t, i, seed] for i in range(len(RAYS[t]))
                                 for seed in VALIDATION_SEEDS])) for t in TASKS]
        results[s] = [*scores, float(np.mean(scores))]
    return max(CANDIDATES, key=lambda s: results[s][-1]), results
