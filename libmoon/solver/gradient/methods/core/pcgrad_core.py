"""PCGrad direction transport for shared parameters, with a resumable task RNG.

Adapted from Yu et al., Algorithm 1 and tianheyu927/PCGrad at
c5fbd7c856526373828074f06875230f7f3ee79e, PCGrad_tf.py (MIT, 2020 Tianhe Yu).
See libmoon/third_party/PCGrad-LICENSE.txt and docs/PCGRAD.md.
"""
import torch


def project_conflicting_gradients(jacobian, orders):
    """Project each task against immutable original gradients of other tasks.

    ``orders[i]`` is a permutation of all task indices except i. Geometry is
    computed in float64; projected rows are returned in the input dtype/device.
    An exactly zero target has no conflicting component and is skipped.
    """
    if (not isinstance(jacobian, torch.Tensor) or jacobian.ndim != 2
            or min(jacobian.shape) == 0 or not jacobian.is_floating_point()):
        raise ValueError('PCGrad requires a nonempty floating (tasks, parameters) Jacobian')
    if not torch.isfinite(jacobian).all():
        raise ValueError('PCGrad requires finite gradients')
    count = len(jacobian)
    if len(orders) != count:
        raise ValueError('One projection order is required per task')
    for i, order in enumerate(orders):
        if (any(isinstance(j, bool) or not isinstance(j, int) for j in order)
                or sorted(order) != [j for j in range(count) if j != i]):
            raise ValueError('Each order must contain every other task exactly once')
    original = jacobian.detach().to(torch.float64)
    projected = original.clone()
    conflicts, zeros = 0, 0
    for i, order in enumerate(orders):
        for j in order:
            target = original[j]
            denominator = target @ target
            if not torch.isfinite(denominator):
                raise FloatingPointError('Nonfinite PCGrad projection norm')
            if denominator == 0:
                zeros += 1
                continue
            inner = projected[i] @ target
            if not torch.isfinite(inner):
                raise FloatingPointError('Nonfinite PCGrad projection product')
            if inner < 0:
                projected[i] -= (inner / denominator) * target
                conflicts += 1
    if not torch.isfinite(projected).all():
        raise FloatingPointError('Nonfinite PCGrad projected gradient')
    # Sum before casting, preserving the author/paper sum convention.
    direction = projected.sum(dim=0).to(jacobian)
    rows = projected.to(jacobian)
    if not torch.isfinite(direction).all() or not torch.isfinite(rows).all():
        raise FloatingPointError('PCGrad direction does not fit the input dtype')
    return direction, rows, dict(conflicting_projections=conflicts, zero_target_skips=zeros)


class PCGradCore:
    """Shared-gradient direction core; private heads are routed by the trainer.

    This core returns a direction, not simplex loss weights. Task permutations
    use an independent CPU generator. With two tasks, each task has one other
    task, so the projection order is unique.
    """
    core_name = 'PCGradCore'
    method_identity = 'pcgrad_shared_sum'

    def __init__(self, seed=0):
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError('seed must be an integer in [0, 2**32)')
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.last_diagnostics = None

    def get_gradient(self, jacobian, *, orders=None):
        if not isinstance(jacobian, torch.Tensor) or jacobian.ndim != 2:
            raise ValueError('PCGrad requires a (tasks, parameters) Jacobian')
        if orders is None:
            orders = []
            for i in range(len(jacobian)):
                other = [j for j in range(len(jacobian)) if j != i]
                permutation = torch.randperm(len(other), generator=self.generator).tolist()
                orders.append([other[k] for k in permutation])
        direction, _, facts = project_conflicting_gradients(jacobian, orders)
        self.last_diagnostics = dict(projection_orders=[list(row) for row in orders], **facts)
        return direction

    def state_dict(self):
        return dict(schema='libmoon.pcgrad.shared_sum.v1',
                    projection_rng=self.generator.get_state().clone())

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get('schema') != 'libmoon.pcgrad.shared_sum.v1':
            raise ValueError('Unsupported PCGrad state schema')
        rng = state.get('projection_rng')
        if not isinstance(rng, torch.Tensor) or rng.dtype != torch.uint8 or rng.ndim != 1:
            raise ValueError('Invalid PCGrad projection RNG state')
        self.generator.set_state(rng.cpu())
        self.last_diagnostics = None
