"""Compare MosT and STCH-Set with one objective per Multi-MNIST client."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, grad, vmap
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector
from torch.utils.data import Subset

from libmoon.metrics import compute_radar_coverage
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.solver.gradient.methods.most_solver import transport_plan
from libmoon.solver.gradient import stch_set_loss
from libmoon.util import get_problem

from federated_profiles import holdout


def client_losses(model, images, targets):
    """Mean cross-entropy over both digits and the examples of each client."""
    logits = model(images.flatten(0, 1))
    losses = [F.cross_entropy(out, labels.reshape(-1), reduction="none")
              for out, labels in zip(logits, targets.unbind(-1))]
    return torch.stack(losses).mean(0).reshape(*targets.shape[:2]).mean(1)


def most_step(models, images, targets):
    """Plain balanced MosT. Compute Jacobian rows only for positive OT mass."""
    with torch.no_grad():
        cost = torch.stack([client_losses(m, images, targets) for m in models], dim=1)
        plan = transport_plan(cost.double().numpy())

    for model, column in zip(models, plan.T):
        active = np.flatnonzero(column > 0)
        params = dict(model.named_parameters())

        def local_loss(weights, batch, labels):
            outputs = functional_call(model, weights, (batch,))
            return torch.stack([F.cross_entropy(h, y)
                                for h, y in zip(outputs, labels.unbind(-1))]).mean()

        rows = vmap(grad(local_loss), in_dims=(None, 0, 0))(
            params, images[active], targets[active])
        jac = torch.cat([rows[key].flatten(1) for key in params], dim=1)
        weighted = jac * jac.new_tensor(column[active, None])
        direction = solve_mgda(weighted) @ weighted
        for p, part in zip(params.values(), direction.split([p.numel() for p in params.values()])):
            p.grad = part.detach().view_as(p)


def run(problem, data, method, seed, *, count=5, steps=150, batch_size=16, lr=.003, mu=.1):
    train, valid = holdout(problem.partition(data.targets))
    rng = np.random.default_rng(seed)
    models = nn.ModuleList([get_problem("FMOL-MULTIMNIST", seed=seed * count + i).build_model()
                            for i in range(count)])
    optimizer = torch.optim.Adam(models.parameters(), lr=lr)
    for step in range(steps):
        indices = np.stack([rng.choice(rows, batch_size, replace=True) for rows in train])
        images, targets = data[indices]
        optimizer.zero_grad(set_to_none=True)
        if method == "MosT":
            most_step(models, images, targets)
        elif method == "STCH-Set":
            costs = torch.stack([client_losses(m, images, targets) for m in models])
            stch_set_loss(costs, mu=mu).backward()
        else:
            raise ValueError("Expected MosT or STCH-Set")
        optimizer.step()
        if (step + 1) % 25 == 0:
            print(method, seed, step + 1, flush=True)
    if not torch.isfinite(parameters_to_vector(models.parameters())).all():
        raise FloatingPointError("Non-finite parameters")
    scores = [[problem.evaluate(m, Subset(data, rows))["accuracy"] for rows in valid]
              for m in models]
    accuracy = np.asarray(scores).mean(axis=2)
    return dict(problem=problem.problem_name, method=method, seed=seed, split_seed=problem.seed,
                clients=problem.clients, alpha=problem.alpha, steps=steps, batch_size=batch_size,
                lr=lr, mu=mu if method == "STCH-Set" else None, models=count,
                held_out=[len(v) for v in valid], accuracy=scores,
                coverage=compute_radar_coverage(accuracy),
                mean_best=float(accuracy.max(axis=0).mean()), torch=str(torch.__version__),
                numpy=np.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=["MosT", "STCH-Set"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    problem = get_problem("FMOL-MULTIMNIST", seed=0, clients=100, alpha=.2)
    data = problem.load_data(args.data_root, "train")
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in ([args.seed] if args.seed is not None else range(5)):
        for method in ([args.method] if args.method else ["MosT", "STCH-Set"]):
            path = args.out / f"{method}-{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            record = run(problem, data, method, seed)
            with path.open("x", encoding="utf8") as fp:
                json.dump(record, fp, allow_nan=False)
                fp.write("\n")
            print(path.name, record["coverage"], record["mean_best"], flush=True)


if __name__ == "__main__":
    main()
