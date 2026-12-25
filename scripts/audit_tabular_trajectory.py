"""Opt-in exact replay of completed tabular epochs using the declared Torch Adam.

Objective values also have a separate float64 NumPy oracle. Replay reuses the
network, autograd, loss kernels and Adam; it is not an independent optimizer
implementation or proof of historical execution. GPU replay needs calibration.
"""
from pathlib import Path

import numpy as np
import torch

from libmoon.problem.mtl.objectives import BinaryCrossEntropyLoss, DEOHyperbolicTangentRelaxation
from libmoon.util.scalarization import mtche
from scripts.audit_tabular_training import audit_trace
from scripts.tabular_checkpoint import dataset_identity, restore_checkpoint


def objective_reference(logits, labels, groups):
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels); s = np.asarray(groups)
    if z.ndim != 1 or not len(z) or y.shape != z.shape or s.shape != z.shape or not np.isfinite(z).all():
        raise ValueError('Finite aligned objective inputs required')
    if not np.isin(y, [0, 1]).all() or not np.isin(s, [0, 1]).all():
        raise ValueError('Binary labels/groups required')
    bce = np.mean(np.maximum(z, 0)-y*z+np.log1p(np.exp(-np.abs(z))))
    probabilities = np.exp(-np.logaddexp(0, -z))
    # Historical objective divides by ALL batch rows, not conditional counts.
    scores = np.tanh(probabilities)
    disparity = abs(scores[(y == 1) & (s == 0)].sum()-scores[(y == 1) & (s == 1)].sum())/len(z)
    return np.array([bce, disparity])


def exact_state(actual, expected, path='state'):
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or actual.dtype != expected.dtype or actual.shape != expected.shape or not torch.equal(actual.cpu(), expected.cpu()):
            raise ValueError(f'{path}: tensor state mismatch')
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f'{path}: state keys mismatch')
        for key in expected: exact_state(actual[key], expected[key], f'{path}.{key}')
    elif isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise ValueError(f'{path}: state sequence mismatch')
        for i, value in enumerate(expected): exact_state(actual[i], value, f'{path}.{i}')
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f'{path}: state value mismatch')


def audit_epoch_trajectory(folder, *, train, validation, expected_protocol_digest, expected_training, device='cpu'):
    """folder is the trial root; expected_training names one completed epoch."""
    folder = Path(folder); epoch = expected_training['epoch_completed']
    if type(epoch) is not int or epoch < 1:
        raise ValueError('Positive completed epoch required')
    if train.split != 'train' or validation.split != 'val':
        raise ValueError('Train and validation identities required')
    current = folder/f'epoch-{epoch:03d}'
    previous = folder/'initial' if epoch == 1 else folder/f'epoch-{epoch-1:03d}'/'checkpoint'
    data = {'train': dataset_identity(train), 'val': dataset_identity(validation)}
    prior_training = dict(expected_training, epoch_completed=epoch-1)
    models, optimizers, _ = restore_checkpoint(previous, expected_protocol_digest=expected_protocol_digest,
                                              expected_data_identity=data, expected_training=prior_training, device=device)
    final_models, final_optimizers, _ = restore_checkpoint(current/'checkpoint', expected_protocol_digest=expected_protocol_digest,
                                                          expected_data_identity=data, expected_training=expected_training, device=device)
    positions = {int(row): i for i, row in enumerate(train.row_indices)}
    objectives = [BinaryCrossEntropyLoss(), DEOHyperbolicTangentRelaxation()]
    updates = 0; examples = 0; oracle_error = np.zeros(2)
    for index, (model, optimizer) in enumerate(zip(models, optimizers)):
        declared_group = torch.optim.Adam(model.parameters(), lr=expected_training['learning_rate']).param_groups[0]
        for state_optimizer in (optimizer, final_optimizers[index]):
            exact_state({k: v for k, v in state_optimizer.param_groups[0].items() if k != 'params'},
                        {k: v for k, v in declared_group.items() if k != 'params'}, 'Adam.configuration')
        trace_path = current/f'train-{index:02d}.npz'
        fixed = expected_training['preferences'][index] if expected_training['scheme'] == 'independent_fixed_preference_bank' else None
        audit_trace(trace_path, row_indices=train.row_indices, seed=expected_training['seed'], epoch=epoch-1,
                    batch_size=expected_training['batch_size'], fixed_preference=fixed)
        with np.load(trace_path, allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        model.train(); offset = 0
        for batch, size in enumerate(arrays['batch_rows']):
            row_ids = arrays['row_indices'][offset:offset+size]; offset += size
            selection = torch.tensor([positions[int(row)] for row in row_ids], dtype=torch.long)
            x = train.x[selection].to(device=device, dtype=torch.float32)
            labels = train.y[selection].to(device); groups = train.s[selection].to(device)
            pref = torch.tensor(arrays['preferences'][batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, pref)['logits']
            values = torch.stack([obj(logits, labels=labels, sensible_attribute=groups) for obj in objectives])
            observed = values.detach().cpu().numpy()
            oracle = objective_reference(logits.detach().cpu().numpy(), labels.cpu().numpy(), groups.cpu().numpy())
            oracle_error = np.maximum(oracle_error, np.abs(observed-oracle))
            if not np.allclose(observed, oracle, rtol=2e-6, atol=2e-7):
                raise ValueError('Independent objective reference mismatch')
            if not np.array_equal(observed, arrays['objectives'][batch]):
                raise ValueError('Replayed objective trace mismatch')
            loss = mtche(values[None], pref[None]).sum()
            if float(loss.detach().cpu()) != arrays['scalar_losses'][batch]:
                raise ValueError('Replayed scalar loss mismatch')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite replay gradient')
            optimizer.step(); updates += 1; examples += int(size)
        exact_state(model.state_dict(), final_models[index].state_dict(), f'model.{index}')
        exact_state(optimizer.state_dict(), final_optimizers[index].state_dict(), f'Adam.{index}')
    return dict(status='completed_epoch_replayed', epoch=epoch, model_count=len(models),
                replay_device=str(device), completed_optimizer_updates=updates, training_examples=examples,
                model_and_Adam_state_equality='exact', objective_trace_equality='exact',
                independent_objective_max_absolute_errors=oracle_error.tolist(),
                independent_objective_tolerance=dict(rtol=2e-6, atol=2e-7),
                optimizer_implementation='declared_torch_Adam_reused',
                failed_prefix_trajectory_verified=False)
