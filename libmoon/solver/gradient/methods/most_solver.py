"""MosT and its few-objective extension (Li et al., arXiv:2403.04099).

Transport rows are objectives and columns are solutions. Only positive-mass
objectives participate in the local min-norm problem, since including an
unmatched zero gradient would make the zero vector a trivial optimum.
"""

import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import eye, kron, vstack

from .base_solver import GradBaseSolver
from .core.mgda_core import solve_mgda


def _uniform_ot(cost):
    n, k = cost.shape
    if n % k == 0 and n <= 1024:
        # Integral assignment to n/k slots per solution is exact in this case.
        rows, slots = linear_sum_assignment(np.repeat(cost, n // k, axis=1))
        plan = np.zeros_like(cost)
        plan[rows, slots // (n // k)] = 1 / n
        return plan
    constraints = vstack((kron(eye(n), np.ones((1, k))), kron(np.ones((1, n)), eye(k))))
    rhs = np.r_[np.full(n, 1 / n), np.full(k, 1 / k)]
    result = linprog(cost.ravel(), A_eq=constraints, b_eq=rhs, method="highs")
    if not result.success:
        raise RuntimeError(f"MosT transport failed: {result.message}")
    return result.x.reshape(n, k)


def transport_plan(cost, tau=0.0):
    """Balanced OT with optional row-maximum regularizer, Eqs. (2)-(5).

    For nonzero tau, alternate between fixing the maximum in each row and
    solving the resulting linear transport problem (a local refinement).
    """
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2 or min(cost.shape) == 0 or not np.isfinite(cost).all():
        raise ValueError("Expected a nonempty finite objective-by-solution cost matrix")
    if not math.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and nonnegative")
    plan = _uniform_ot(cost)
    if tau and cost.shape[0] % cost.shape[1]:
        for _ in range(20):
            adjusted = cost.copy()
            adjusted[np.arange(len(plan)), plan.argmax(axis=1)] -= tau
            update = _uniform_ot(adjusted)
            if ((update - plan) * adjusted).sum() >= 0:
                break
            plan = update
    return plan


class MosTCore:
    """One balanced transport and weighted MGDA step, with fixed mixtures."""

    core_name = "MosTCore"

    def __init__(self, *, n_aux=None, seed=0, tau=0.0):
        if n_aux is not None and (type(n_aux) is not int or n_aux < 0):
            raise ValueError("n_aux must be a nonnegative integer or None")
        if type(seed) is not int or seed < 0 or not math.isfinite(tau) or tau < 0:
            raise ValueError("Invalid seed or tau")
        self.n_aux, self.seed, self.tau = n_aux, seed, tau
        self.mixtures = self.plan = None

    @torch.no_grad()
    def get_gradient(self, jacobian, inputs, losses):
        if (
            jacobian.ndim != 3
            or jacobian.shape[:2] != losses.shape
            or jacobian.shape[::2] != inputs.shape
            or not torch.isfinite(jacobian).all()
        ):
            raise ValueError("Invalid MosT Jacobian or population dimensions")
        k, n = losses.shape
        count = self.n_aux if self.n_aux is not None else (4 * k - n if n < k else 0)
        if self.mixtures is None or self.mixtures.shape != (n + count, n):
            rng = np.random.default_rng(self.seed)
            self.mixtures = np.vstack((np.eye(n), rng.dirichlet(np.ones(n), size=count)))
        cost = self.mixtures @ losses.detach().cpu().double().numpy().T
        self.plan = transport_plan(cost, self.tau)
        gradients = []
        for jac, column in zip(jacobian, self.plan.T):
            active = column > 0
            mixture = self.mixtures[active] * column[active, None]
            weighted = torch.as_tensor(mixture, device=jac.device, dtype=jac.dtype) @ jac
            gradients.append(solve_mgda(weighted) @ weighted)
        return torch.stack(gradients).to(inputs)


class MosTSolver(GradBaseSolver):
    """Finite-set MosT with LibMOON's projected Adam and one OT solve per update.

    Only the shape of optional prefs matters. No preference rays are enforced.
    Set n_aux=0 for plain MosT, or specify the number of Dirichlet mixtures.
    """

    def __init__(
        self,
        problem,
        prefs=None,
        step_size=1e-3,
        n_epoch=500,
        tol=None,
        *,
        n_aux=None,
        seed=0,
        tau=0.0,
        hv_ref=None,
        record_history=True,
    ):
        if getattr(problem, "n_cons", 0):
            raise ValueError("MosT supports unconstrained and box-constrained problems")
        self.problem, self.prefs = problem, prefs
        self.solver_name = "MosT"
        core = MosTCore(n_aux=n_aux, seed=seed, tau=tau)
        super().__init__(
            step_size, n_epoch, tol, core, hv_ref=hv_ref, record_history=record_history
        )

    def solve(self, x_init):
        self.core_solver.plan = None
        prefs = self.prefs
        if prefs is None:
            prefs = torch.ones((len(x_init), self.problem.n_obj)) / self.problem.n_obj
        return super().solve(self.problem, x_init, prefs)
