"""Single-process, full-participation FMOL simulation from DREAM, Algorithm 1."""

from copy import deepcopy

import numpy as np
from scipy.optimize import minimize
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import default_collate

from libmoon.problem.federated import positive_int


def _project(v):
    ordered = np.sort(v)[::-1]
    offsets = (ordered.cumsum() - 1) / np.arange(1, v.size + 1)
    return np.maximum(v - offsets[ordered > offsets][-1], 0)


def _weights(method, gram, previous, weight_lr):
    if method == "step":
        return _project(previous - weight_lr * (gram @ previous))
    result = minimize(
        lambda w: 0.5 * w @ gram @ w, previous, jac=lambda w: gram @ w,
        method="SLSQP", bounds=[(0., 1.)] * len(previous),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                     "jac": lambda w: np.ones_like(w)},
        options={"ftol": 1e-12, "maxiter": 300},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"DREAM weight optimization failed: {result.message}")
    return _project(result.x)


class FederatedTrainer:
    """Synchronous CPU reference implementation with one task model per local update.

    The training dataset supplies (image, task_labels) rows and a targets matrix.
    Each round starts from the same global parameters for every client and task.
    Only the global model is evaluated. No test data enter the training loop.
    """

    def __init__(self, problem, train, *, method="exact", model=None, local_steps=None,
                 batch_size=16, local_lr=0.05, server_lr=1., gamma=0.5, rho=0.1,
                 weight_lr=0.05, correction=None, weights=None):
        if method not in ("exact", "step", "fedavg"):
            raise ValueError("Choose exact, step, or fedavg")
        rates = np.array([local_lr, server_lr, gamma, rho, weight_lr])
        if not np.isfinite(rates).all() or (rates <= 0).any() or gamma > 1:
            raise ValueError("Expected positive finite rates and 0 < gamma <= 1")
        self.problem, self.train, self.method = problem, train, method
        self.batch_size = positive_int(batch_size, "batch_size")
        self.steps = positive_int(problem.local_steps if local_steps is None else local_steps,
                                  "local_steps")
        self.local_lr, self.server_lr, self.gamma, self.rho, self.weight_lr = rates
        self.indices = problem.partition(train.targets)
        self.model = problem.build_model() if model is None else deepcopy(model).cpu()
        self.model.train()
        self.rounds = 0
        self.rng = np.random.default_rng(problem.seed)
        m = problem.n_obj
        self.weights = np.full(m, 1 / m) if weights is None else np.array(weights, dtype=float)
        if (self.weights.shape != (m,) or not np.isfinite(self.weights).all()
                or np.any(self.weights < 0) or not np.isclose(self.weights.sum(), 1)):
            raise ValueError("Expected one non-negative weight per task summing to one")
        self.correction = np.eye(m) if correction is None else np.array(correction, dtype=float)
        if self.correction.shape != (m, m) or not np.isfinite(self.correction).all():
            raise ValueError("Expected a finite square task correction matrix")
        if method == "fedavg" and correction is not None:
            raise ValueError("FedAvg uses fixed weights without task correction")
        flat = parameters_to_vector(self.model.parameters()).detach()
        if method != "fedavg":
            self.previous = flat.new_zeros(m, len(flat))
            self.controls = flat.new_zeros(problem.clients, m, len(flat))

    def _local(self, model, start, client, task):
        vector_to_parameters(start.clone(), model.parameters())
        for _ in range(self.steps):
            rows = self.rng.choice(self.indices[client], self.batch_size, replace=True)
            x, y = default_collate([self.train[int(i)] for i in rows])
            model.zero_grad(set_to_none=True)
            losses = self.problem.losses(model, x, y)
            if task is None:
                (losses @ losses.new_tensor(self.weights)).backward()
            else:
                losses[task].backward()
            grad = parameters_to_vector([p.grad for p in model.parameters()])
            if task is not None:
                grad.mul_(self.gamma).add_(self.controls[client, task])
                grad.add_(self.previous[task], alpha=1 - self.gamma)
            with torch.no_grad():
                vector_to_parameters(parameters_to_vector(model.parameters()) - self.local_lr * grad,
                                     model.parameters())
        return start - parameters_to_vector(model.parameters()).detach()

    def step(self):
        """Run one round, returning the simplex weights used in that round."""
        local = deepcopy(self.model)
        start = parameters_to_vector(self.model.parameters()).detach()
        if self.method == "fedavg":
            differences = [self._local(local, start, i, None) for i in range(self.problem.clients)]
            direction = torch.stack(differences).mean(0)
            weights = self.weights
        else:
            updates = torch.empty_like(self.controls)
            for i in range(self.problem.clients):
                for task in range(self.problem.n_obj):
                    updates[i, task] = self._local(local, start, i, task)
            updates.div_(self.local_lr * self.steps)
            current = updates.mean(0)
            # Equation 7 uses the previous round for the projected step.
            source = self.previous if self.method == "step" else current
            transformed = self.correction @ source.double().numpy()
            gram = transformed @ transformed.T + self.rho * np.eye(len(transformed))
            weights = _weights(self.method, gram, self.weights, self.weight_lr)
            direction = current.new_tensor(weights @ self.correction) @ current
        new = start - self.server_lr * direction
        if not torch.isfinite(new).all():
            raise FloatingPointError("Non-finite global parameters")
        if self.method != "fedavg":
            self.controls.add_(current.unsqueeze(0) - updates)
            self.previous = current
        vector_to_parameters(new, self.model.parameters())
        self.weights = weights
        self.rounds += 1
        return self.weights.copy()
