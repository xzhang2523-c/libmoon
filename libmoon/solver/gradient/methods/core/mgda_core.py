import torch
from numpy import array
import numpy as np
from libmoon._optional import matrix, solvers
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def solve_mgda_analy(grad_1, grad_2):
    '''
        Solve_mgda_analy only support 2-objective case.
        grad_i.shape: (n,).
        This function support grad_i as both Tensor and numpy.
    '''
    # As in the multi-objective QP, a common positive scale leaves the
    # minimizer unchanged. Promote before products: finite float32 inputs
    # can otherwise overflow (or underflow) while forming squared norms.
    if isinstance(grad_1, torch.Tensor):
        if not isinstance(grad_2, torch.Tensor) or grad_1.device != grad_2.device:
            raise ValueError('MGDA gradient vectors must share a tensor device')
        if not grad_1.is_floating_point() or not grad_2.is_floating_point():
            raise ValueError('MGDA requires floating-point gradients')
        first, second = grad_1.to(torch.float64), grad_2.to(torch.float64)
        finite = lambda x: bool(torch.isfinite(x).all())
        maximum = lambda x: x.abs().max()
    else:
        first, second = np.asarray(grad_1, dtype=np.float64), np.asarray(grad_2, dtype=np.float64)
        finite = lambda x: np.isfinite(x).all()
        maximum = lambda x: np.max(np.abs(x))
    if first.ndim != 1 or first.shape != second.shape or len(first) == 0:
        raise ValueError('MGDA requires equally sized nonempty gradient vectors')
    if not finite(first) or not finite(second):
        raise ValueError('MGDA requires finite gradients')
    scale = max(maximum(first), maximum(second))
    if scale > 0:
        first, second = first / scale, second / scale
    v1v1 = first @ first
    v2v2 = second @ second
    v1v2 = first @ second

    if v1v2 >= v1v1:
        gamma = 1.0
    elif v1v2 >= v2v2:
        gamma = 0.0
    else:
        gamma = -1.0 * ((v1v2 - v2v2) / (v1v1 + v2v2 - 2 * v1v2))
    if isinstance(grad_1, torch.Tensor):
        gamma = torch.as_tensor(gamma, device=grad_1.device, dtype=grad_1.dtype)
        coeff = torch.stack((gamma, 1 - gamma))
    else:
        coeff = torch.tensor([gamma, 1 - gamma])
    # gw = coeff[0] * grad_1 + coeff[1] * grad_2
    # else:
    #     return gw
    return coeff





def solve_mgda(Jacobian):
    '''
        Input Jacobian: (m,n).
        Output alpha: (m,)
    '''

    # m : n_obj
    # n : n_var

    if not isinstance(Jacobian, torch.Tensor):
        raise TypeError('MGDA requires a tensor Jacobian')
    if Jacobian.ndim != 2 or min(Jacobian.shape) == 0:
        raise ValueError('MGDA requires a nonempty (objectives, variables) Jacobian')
    if not Jacobian.is_floating_point():
        raise ValueError('MGDA requires floating-point gradients')
    m = Jacobian.shape[0]
    if m == 1:
        if not torch.isfinite(Jacobian).all():
            raise ValueError('MGDA requires finite gradients')
        return torch.ones(1, dtype=Jacobian.dtype, device=Jacobian.device)
    if m == 2:
        return solve_mgda_analy(Jacobian[0], Jacobian[1])
    return solve_mgda_batch(Jacobian.unsqueeze(0))[0]


def solve_mgda_batch(jacobian):
    """One simplex problem per row. Only compact Gram matrices enter CPU QPs."""
    if (not isinstance(jacobian, torch.Tensor) or jacobian.ndim != 3
            or min(jacobian.shape) < 1 or not jacobian.is_floating_point()):
        raise ValueError("Expected nonempty floating Jacobians (K,M,D)")
    if not torch.isfinite(jacobian).all():
        raise ValueError("MGDA requires finite gradients")
    jac = jacobian.detach().double()
    scale = jac.abs().amax(dim=(1, 2), keepdim=True)
    jac = jac / torch.where(scale > 0, scale, 1.)
    if jac.shape[1] == 2:
        first, second = jac.unbind(dim=1)
        difference = second - first
        norm2 = difference.square().sum(dim=-1)
        numerator = (second * difference).sum(dim=-1)
        gamma = numerator / torch.where(norm2 > 0, norm2, 1.)
        gamma = torch.where(norm2 > 0, gamma.clamp(0., 1.), 1.).to(jacobian)
        return torch.stack((gamma, 1 - gamma), dim=1)
    grams = jac @ jac.transpose(1, 2)
    return solve_gram_batch(grams).to(jacobian)


def solve_gram_batch(grams):
    """Solve pre-scaled finite Gram problems in float64, preserving device."""
    m = grams.shape[-1]
    if m == 1:
        return grams.new_ones((len(grams), 1))
    if m == 2:
        a, b, c = grams[:, 0, 0], grams[:, 0, 1], grams[:, 1, 1]
        norm2 = (a - b) + (c - b)
        fraction = (c - b) / torch.where(norm2 > 0, norm2, 1.)
        gamma = torch.where(b >= a, 1., torch.where(b >= c, 0., fraction))
        return torch.stack((gamma, 1 - gamma), dim=1)
    # One device-to-host copy for all K subproblems. Keep the original certificate.
    weights = np.stack([_solve_gram(q) for q in grams.detach().cpu().numpy()])
    return torch.as_tensor(weights, device=grams.device, dtype=grams.dtype)


def _solve_gram(Q):
    m = len(Q)
    if not np.any(Q):
        return np.full(m, 1.0 / m)
    Q = matrix(np.float64(Q))
    p = np.zeros(m)
    A = np.ones(m)

    A = matrix(A, (1, m))
    b = matrix(1.0)

    G_cvx = -np.eye(m)
    h = [0.0] * m
    h = matrix(h)

    G_cvx = matrix(G_cvx)
    p = matrix(p)
    # Leave margin between the backend stopping criterion and the original
    # certificate below. At a relative-gap boundary, recomputing the primal
    # from feasible coefficients can otherwise exceed that same threshold
    # by one rounding unit despite an "optimal" backend status.
    sol = solvers.qp(Q, p, G_cvx, h, A, b,
                     options=dict(solvers.options, abstol=1e-14, reltol=1e-12,
                                  feastol=1e-10, refinement=4))

    if sol['status'] != 'optimal':
        raise RuntimeError(f"MGDA QP failed: {sol['status']}")
    res = np.asarray(sol['x'], dtype=np.float64).reshape(m)
    # CVXOPT's optimal status permits feasibility residuals at feastol.
    # Round only that numerical boundary error, then certify the feasible
    # point against the original dual bound and unchanged QP tolerances.
    if (not np.isfinite(res).all() or res.min() < -1e-10
            or abs(res.sum() - 1.0) > 1e-10):
        raise RuntimeError('MGDA QP returned an infeasible simplex point')
    alpha = np.maximum(res, 0.0)
    alpha /= alpha.sum()
    primal = float(.5 * alpha @ np.asarray(Q) @ alpha)
    dual = float(sol['dual objective'])
    gap_limit = max(1e-12, 1e-10 * abs(dual))
    if not np.isfinite(dual) or primal - dual > gap_limit:
        raise RuntimeError('MGDA feasible coefficients failed the original QP gap tolerance')
    return alpha
