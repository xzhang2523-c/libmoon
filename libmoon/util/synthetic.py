import torch
import numpy as np

def synthetic_init(problem, prefs):

    n_prob = len(prefs)
    device = prefs.device if isinstance(prefs, torch.Tensor) else None
    dtype = prefs.dtype if isinstance(prefs, torch.Tensor) and prefs.is_floating_point() else torch.get_default_dtype()
    if 'lbound' in dir(problem):
        if problem.problem_name == 'VLMOP1':
            x0 = torch.rand(n_prob, problem.n_var, device=device, dtype=dtype) * 2 / np.sqrt(problem.n_var) - 1 / np.sqrt(problem.n_var)
            lower = torch.as_tensor(problem.lbound, device=device, dtype=dtype)
            upper = torch.as_tensor(problem.ubound, device=device, dtype=dtype)
            x0 = torch.clamp(x0, lower, upper)
        else:
            lower = torch.as_tensor(problem.lbound, device=device, dtype=dtype)
            upper = torch.as_tensor(problem.ubound, device=device, dtype=dtype)
            x0 = lower + torch.rand(n_prob, problem.n_var, device=device, dtype=dtype) * (upper - lower)
    else:
        x0 = torch.rand(n_prob, problem.n_var, device=device, dtype=dtype) * 20 - 10

    return x0
