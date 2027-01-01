import torch


def jacobian_backend_for(problem, backend="auto"):
    """Only a concrete problem can opt in. Subclasses must renew the contract."""
    if backend not in ("auto", "batched", "exact_diagonal", "torch_func"):
        raise ValueError("Unknown jacobian_backend")
    independent = type(problem).__dict__.get("independent_rows") is True
    if hasattr(problem, "__dict__") and {"evaluate", "_evaluate_torch"} & vars(problem).keys():
        independent = False
    if backend == "auto":
        return "batched" if independent else "exact_diagonal"
    if backend != "exact_diagonal" and not independent:
        raise ValueError("Fast Jacobians require a concrete independent_rows=True problem")
    return backend


def get_moo_Jacobian_batch(x_batch, y_batch, n_obj, *, jacobian_backend="auto", problem=None):
    """Return dy[i, j]/dx[i, :] with shape (particles, objectives, variables).

    Without a declared row contract the default extracts exact diagonal blocks,
    including for coupled populations. Only torch_func repeats a pure forward.
    The original graph and any pre-existing input .grad are left intact.
    """
    if (x_batch.ndim != 2 or y_batch.shape != (len(x_batch), n_obj)
            or not len(x_batch) or n_obj < 1):
        raise ValueError("Expected nonempty decisions (K,D) and objectives (K,M)")
    backend = jacobian_backend_for(problem, jacobian_backend)
    if backend == "batched":
        return torch.stack([
            torch.autograd.grad(value, x_batch, retain_graph=True)[0]
            for value in y_batch.sum(dim=0).unbind()
        ], dim=1)
    if backend == "torch_func":
        def single(row):
            return problem.evaluate(row.unsqueeze(0)).squeeze(0)
        return torch.func.vmap(torch.func.jacrev(single))(x_batch.detach()).detach()
    # Index individual scalars. Backpropagating through an unbind of K rows
    # would materialize K gradient outputs for every single diagonal block.
    return torch.stack([torch.stack([
        torch.autograd.grad(y_batch[i, j], x_batch, retain_graph=True)[0][i]
        for j in range(n_obj)
    ]) for i in range(len(x_batch))])


def get_moo_Jacobian(x, y, n_obj):
    return torch.stack([
        torch.autograd.grad(y[obj_idx], x, retain_graph=True)[0]
        for obj_idx in range(n_obj)
    ])

def flatten_grads(grads_dict):
    return torch.cat([v.reshape(-1) for v in grads_dict.values()])

def evaluate_mtl_objectives(outputs, batch, objectives):
    """Route each task to its named output; single-head tasks use ``logits``."""
    return [objective(outputs[getattr(objective, 'logits_name', 'logits')], **batch)
            for objective in objectives]

def calc_gradients_mtl(data, batch, model, objectives, *, losses=None, include_private=False):
    """Task gradients in a fixed parameter order, without modifying ``.grad``.

    Pass the training losses to reuse their forward graph (including stochastic
    layers and stateful buffers). Otherwise evaluate all tasks in one forward.
    Unused parameters retain zero columns. By default private task heads are
    excluded; full-parameter transport can request them explicitly.
    """
    private = model.private_params() if hasattr(model, 'private_params') else []
    parameters = [(name, parameter) for name, parameter in model.named_parameters()
                  if parameter.requires_grad and (include_private or not any(
                      name == key or name.startswith(key + '.') for key in private))]
    if not parameters:
        raise ValueError('MTL Jacobian requires at least one selected trainable parameter')
    if losses is None:
        logits = model(data)
        losses = evaluate_mtl_objectives(logits, batch, objectives)
    gradients = []
    tensors = [parameter for _, parameter in parameters]
    for loss in losses:
        values = (torch.autograd.grad(loss, tensors, retain_graph=True, allow_unused=True)
                  if loss.requires_grad else [None] * len(tensors))
        gradients.append({name: torch.zeros_like(parameter) if value is None else value.detach().clone()
                          for (name, parameter), value in zip(parameters, values)})
    return gradients

def get_grads_from_model(loss, model):
    G = [0,] * len(loss)
    for idx, l in enumerate(loss):
        model.zero_grad()
        l.backward(retain_graph=True)
        G[idx] = get_flatten_grad(model)
    return torch.stack(G)

def get_flatten_grad(model):
    grad = []
    for param in model.parameters():
        if param.grad is not None:
            grad.append(param.grad.view(-1))
        else:
            grad.append(torch.zeros_like(param.view(-1)))
    grad = torch.cat(grad)
    return grad

def numel_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
