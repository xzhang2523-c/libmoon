import torch
from numpy import array
import numpy as np
from cvxopt import matrix, solvers
solvers.options['show_progress'] = False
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
    else:
        # A common positive scale does not change the simplex minimizer.
        # Form the Gram matrix in float64 after scaling to avoid dependence
        # on the QP solver's absolute tolerance and input-precision overflow.
        jac = Jacobian.detach().to(device='cpu', dtype=torch.float64).numpy()
        if not np.isfinite(jac).all():
            raise ValueError('MGDA requires finite gradients')
        scale = np.max(np.abs(jac))
        if scale == 0:
            return torch.full((m,), 1.0 / m, dtype=Jacobian.dtype, device=Jacobian.device)
        jac = jac / scale
        Q = jac @ jac.T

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
        return torch.as_tensor(alpha, dtype=Jacobian.dtype, device=Jacobian.device)


