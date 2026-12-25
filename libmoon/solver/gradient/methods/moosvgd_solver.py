"""MOO-SVGD transports minimum-norm decision gradients between particles.

The default kernel retains the author's explicit no-bracket convention in
https://github.com/gnobitab/MultiObjectiveSampling/blob/main/zdt/moosvgd.py.
"""
import math
import torch
from .core.mgda_core import solve_mgda
from .base_solver import GradBaseSolver


def median(tensor):
    flat = tensor.detach().flatten().sort().values
    n = len(flat)
    return (flat[(n-1)//2] + flat[n//2]) / 2


def kernel_functional_rbf(losses, bandwidth=5e-6, mode='legacy'):
    """legacy: exp(-d2/bandwidth * median(d2)/log(n)); fixed: exp(-d2/bandwidth).

    Bandwidth in fixed mode is the squared-distance denominator, not its sqrt.
    Median is detached, matching the original implementation. Singleton legacy
    kernel has value one and zero derivative (no repulsion).
    """
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError('bandwidth must be positive and finite')
    if losses.ndim != 2 or len(losses) == 0 or not torch.isfinite(losses).all():
        raise ValueError('Expected a nonempty finite loss matrix')
    distance = ((losses[:, None] - losses[None, :]) ** 2).sum(dim=2)
    if mode == 'legacy':
        h = median(distance) / math.log(len(losses)) if len(losses) > 1 else distance.new_zeros(())
        return torch.exp(-distance / bandwidth * h)
    if mode == 'fixed':
        return torch.exp(-distance / bandwidth)
    raise ValueError("kernel mode must be 'legacy' or 'fixed'")


def get_svgd_gradient(Jacobian_array, inputs, losses, bandwidth=5e-6, kernel_mode='legacy',
                      gradient_normalization='none'):
    """Return the descent gradient (particles, decision dimensions).

    Assumes each particle's losses depend on its own decision vector. Transporting
    objective coefficients before multiplying by the recipient's Jacobian is not
    equivalent when the particles have different Jacobians.

    ``particle_l2`` normalizes each objective/variable column across particles,
    matching the normalization axis in the author's ZDT runner. It affects only
    MGDA and transport; kernel repulsion uses the original objective Jacobian.
    This is not full reproduction of that runner: exact MGDA endpoint weights,
    optimizer settings, and projection bounds remain LibMOON's conventions.
    """
    jac = Jacobian_array.detach()
    if jac.ndim != 3 or jac.shape[:2] != losses.shape or jac.shape[0] != len(inputs):
        raise ValueError('Jacobian, losses, and inputs have inconsistent dimensions')
    if not torch.isfinite(jac).all():
        raise ValueError('SVGD Jacobians must be finite')
    if gradient_normalization not in ('none', 'particle_l2'):
        raise ValueError("gradient_normalization must be 'none' or 'particle_l2'")
    transport_jac = (torch.nn.functional.normalize(jac, dim=0)
                     if gradient_normalization == 'particle_l2' else jac)
    alpha = torch.stack([solve_mgda(row) for row in transport_jac])
    gradients = torch.einsum('pm,pmn->pn', alpha, transport_jac)
    loss_var = losses.detach().clone().requires_grad_(True)
    kernel = kernel_functional_rbf(loss_var, bandwidth=bandwidth, mode=kernel_mode)
    # Half the full symmetric kernel derivative removes double counting.
    derivative = torch.autograd.grad(kernel.sum(), loss_var)[0]
    repulsion_in_descent = .5 * torch.einsum('pm,pmn->pn', derivative, jac)
    return ((kernel.detach() @ gradients + repulsion_in_descent) / len(losses)).detach()


def get_svgd_alpha_array(Jacobian_array, loss_array, input):
    raise NotImplementedError('SVGD transports decision gradients; use get_svgd_gradient, not local objective weights')


class MOOSVGDCore:
    def __init__(self, n_var, prefs, bandwidth=5e-6, kernel_mode='legacy',
                 gradient_normalization='none'):
        self.core_name = 'MOOSVGDCore'
        self.bandwidth, self.kernel_mode = bandwidth, kernel_mode
        if gradient_normalization not in ('none', 'particle_l2'):
            raise ValueError("gradient_normalization must be 'none' or 'particle_l2'")
        self.gradient_normalization = gradient_normalization
        kernel_functional_rbf(torch.zeros(1, 2), bandwidth, kernel_mode)

    def get_gradient(self, Jacobian, inputs, losses):
        return get_svgd_gradient(Jacobian, inputs, losses, self.bandwidth, self.kernel_mode,
                                 self.gradient_normalization)

    def get_alpha_array(self, Jacobian, losses):
        return get_svgd_alpha_array(Jacobian, losses, None)


class MOOSVGDSolver(GradBaseSolver):
    def __init__(self, problem, prefs=None, step_size=1e-3, n_epoch=500, tol=1e-3,
                 folder_name=None, bandwidth=5e-6, kernel_mode='legacy',
                 gradient_normalization='none'):
        self.folder_name, self.problem, self.prefs = folder_name, problem, prefs
        self.n_prob = len(prefs)
        self.core_solver = MOOSVGDCore(problem.n_var, prefs, bandwidth, kernel_mode,
                                      gradient_normalization)
        self.solver_name = 'MOOSVGD'
        super().__init__(step_size, n_epoch, tol, self.core_solver)

    def solve(self, x_init):
        return super().solve(self.problem, x_init, self.prefs)
