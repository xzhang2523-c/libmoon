"""Bind saved validation predictions to a restored complete model bank.

Uses the checkpoint format reader, but a separate inference loop from the trial
evaluator. Exact replay is intentional: cross-device approximate replay needs a
separate, calibrated policy and cannot silently pass this audit.
"""
from pathlib import Path

import numpy as np
import torch

from scripts.audit_tabular_validation import audit_validation
from scripts.tabular_checkpoint import dataset_identity, restore_checkpoint


def audit_checkpoint_predictions(folder, *, train, validation, expected_protocol_digest,
                                 expected_training, device='cpu'):
    folder = Path(folder)
    if train.split != 'train' or validation.split != 'val':
        raise ValueError('Train and validation identities required')
    if set(np.asarray(train.row_indices)) & set(np.asarray(validation.row_indices)):
        raise ValueError('Train and validation rows overlap')
    if list(train.feature_names) != list(validation.feature_names):
        raise ValueError('Feature order mismatch')
    if train.x.ndim != 2 or validation.x.ndim != 2 or train.x.shape[1] != validation.x.shape[1]:
        raise ValueError('Input dimensions mismatch')
    if train.x.dtype != torch.float32 or validation.x.dtype != torch.float32:
        raise ValueError('Float32 features required')
    batch_size = expected_training['batch_size']
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Positive integer batch size required')
    metric_audit = audit_validation(folder, expected_dataset=validation,
                                    expected_preferences=expected_training['preferences'])
    models, _, metadata = restore_checkpoint(
        folder/'checkpoint', expected_protocol_digest=expected_protocol_digest,
        expected_data_identity={'train': dataset_identity(train), 'val': dataset_identity(validation)},
        expected_training=expected_training, device=device)
    if metadata['input_dim'] != train.x.shape[1]:
        raise ValueError('Checkpoint input dimension mismatch')
    with np.load(folder/'validation.npz', allow_pickle=False) as saved:
        expected_logits = saved['logits']
    preferences = np.asarray(expected_training['preferences'], dtype=np.float32)
    replay = np.empty_like(expected_logits)
    with torch.inference_mode():
        for i, pref in enumerate(preferences):
            model = models[0] if len(models) == 1 else models[i]
            model.eval()
            pref_tensor = torch.as_tensor(pref, device=device)
            for start in range(0, len(validation.x), batch_size):
                stop = min(start+batch_size, len(validation.x))
                output = model(validation.x[start:stop].to(device), pref_tensor)['logits']
                values = output.detach().cpu().numpy()
                if values.shape != (stop-start,) or values.dtype != np.float32 or not np.isfinite(values).all():
                    raise ValueError('Invalid checkpoint prediction shape/dtype/value')
                replay[i, start:stop] = values
    delta = np.abs(replay.astype(np.float64)-expected_logits.astype(np.float64))
    changes = int(np.count_nonzero((replay >= 0) != (expected_logits >= 0)))
    if not np.array_equal(replay, expected_logits):
        raise ValueError(f'Checkpoint logits mismatch: max_abs={delta.max()}, class_changes={changes}')
    return dict(status='validated', scope='checkpoint_predictions_and_validation_metrics',
                replay_device=str(device), equality='exact', model_count=len(models),
                prediction_count=int(replay.size), max_absolute_logit_error=float(delta.max()),
                threshold_class_changes=changes, validation_metrics=metric_audit,
                training_trajectory_verified=False)
