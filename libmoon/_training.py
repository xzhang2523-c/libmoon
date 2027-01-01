"""First-order scalar-loss aggregation on one existing PyTorch graph."""
import torch


def _gram(losses, targets):
    """Recompute gradient pairs, retaining at most two task gradients.

    Scale before taking products, then restore relative task magnitudes. Zero
    columns for disconnected parameters need no allocation. No CPU gradient copy.
    """
    def gradients(loss):
        return torch.autograd.grad(loss, targets, allow_unused=True, retain_graph=True)

    m = len(losses)
    gram = losses.new_zeros((m, m), dtype=torch.float64)
    scales = gram.new_zeros(m)
    for i, loss in enumerate(losses):
        left = gradients(loss)
        norms = [v.detach().abs().amax().double() for v in left if v is not None and v.numel()]
        if not norms:
            raise ValueError("Every loss must be connected to the aggregation targets")
        scales[i] = torch.stack(norms).max()
        for j in range(i + 1):
            right = left if j == i else gradients(losses[j])
            # A zero task has zero products, including with every other task.
            scale = torch.maximum(scales[i], scales[j])
            scale = torch.where(scale > 0, scale, 1.)
            for a, b in zip(left, right):
                if a is not None and b is not None:
                    gram[i, j] += ((a.double() / scale) * (b.double() / scale)).sum()
            gram[j, i] = gram[i, j]
            del right
        del left
    if not torch.isfinite(gram).all() or not torch.isfinite(scales).all():
        raise FloatingPointError("Non-finite task gradient")
    maximum = scales.max()
    factors = torch.maximum(scales[:, None], scales[None, :]) / torch.where(maximum > 0, maximum, 1.)
    return gram * factors.square()


def backward(losses, *, parameters, method="MGDA", representation=None, weights=None,
             retain_graph=False):
    """Accumulate a weighted VJP in selected leaves and return detached weights.

    MGDA uses all selected parameters. MGDAUB estimates weights on the supplied
    shared representation. LS uses fixed coefficients. No forward pass is rerun.
    Clear gradients and step the optimizer in the caller as for Tensor.backward.
    """
    if not isinstance(losses, torch.Tensor):
        losses = torch.stack(tuple(losses))
    if (losses.ndim != 1 or not losses.numel() or not losses.requires_grad
            or not losses.is_floating_point() or not torch.isfinite(losses).all()):
        raise ValueError("Expected a finite differentiable vector of scalar losses")
    params = tuple(p for p in parameters if p.requires_grad)
    if (not params or len({id(p) for p in params}) != len(params)
            or any(not p.is_leaf or not p.is_floating_point() or p.device != losses.device for p in params)):
        raise ValueError("Select distinct trainable floating leaves on the loss device")
    key = method.lower()
    if (representation is not None) != (key == "mgdaub"):
        raise ValueError("Only MGDAUB requires a shared representation")
    if key == "ls":
        alpha = (torch.ones_like(losses) / len(losses) if weights is None else
                 torch.as_tensor(weights, dtype=losses.dtype, device=losses.device).detach())
        if (alpha.shape != losses.shape or not torch.isfinite(alpha).all()
                or (alpha < 0).any() or not (alpha > 0).any()):
            raise ValueError("Expected finite nonnegative LS weights with positive sum")
    elif key in ("mgda", "mgdaub") and weights is None:
        from .solver.gradient.methods.core.mgda_core import solve_gram_batch
        targets = params
        if key == "mgdaub":
            if (not isinstance(representation, torch.Tensor) or not representation.requires_grad
                    or representation.device != losses.device or not representation.is_floating_point()):
                raise ValueError("Expected a differentiable shared representation on the loss device")
            targets = (representation,)
        gram = _gram(losses, targets)
        alpha = solve_gram_batch(gram.unsqueeze(0))[0].to(losses)
    else:
        raise ValueError("Choose MGDA, MGDAUB or LS. Only LS accepts weights")
    grads = torch.autograd.grad(losses, params, grad_outputs=alpha, retain_graph=retain_graph,
                                allow_unused=True)
    used = [(p, g) for p, g in zip(params, grads) if g is not None]
    if not used:
        raise ValueError("Losses are disconnected from the selected parameters")
    if not all(torch.isfinite(g).all() for _, g in used):
        raise FloatingPointError("Non-finite aggregate gradient")
    with torch.no_grad():
        for p, g in used:
            if p.grad is None:
                p.grad = g.detach().clone()
            else:
                p.grad.add_(g)
    return alpha.detach()
