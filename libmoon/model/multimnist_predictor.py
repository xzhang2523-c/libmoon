"""Independent two-task evaluation and portable MultiMNIST inference bundles.

Bundles contain only JSON metadata and tensor weights. They do not contain a
dataset, optimizer, RNG state, or a promise that an author dataset was used.
The image recipe preserves array values and casts to float32: no scaling,
normalization, cropping or resizing is inferred.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from libmoon.model.lenet import MultiLeNet


@contextmanager
def _evaluation_mode(model):
    # Restoring only model.train(previous) would lose mixed submodule modes.
    previous = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in previous:
            module.training = training


def _model_device_dtype(model):
    value = next(model.parameters(), None)
    if value is None:
        value = next(model.buffers(), None)
    return (value.device, value.dtype if value.is_floating_point() else torch.float32) if (
        value is not None) else (torch.device('cpu'), torch.float32)


def _labels(value, count, device):
    value = torch.as_tensor(value, device=device)
    if value.shape != (count,) or value.dtype not in (
            torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError('Expected one integer digit label per image and task')
    if (value < 0).any() or (value > 9).any():
        raise ValueError('MultiMNIST digit labels must be in [0, 9]')
    return value.long()


def evaluate_multimnist(model, loader):
    """Return sample-weighted CE and accuracy for the rows yielded by ``loader``.

    Batches use ``data``, ``labels_l``, ``labels_r``. All yielded rows, including
    a short final batch, contribute once. The caller selects the evaluation
    split/sampler; this function never creates or reads a training dataset.
    Results are JSON-compatible Python numbers. Empty evaluation is rejected.
    The model's device is retained and every submodule's prior mode is restored,
    including when evaluation raises an exception.
    """
    device, dtype = _model_device_dtype(model)
    count = 0
    loss = {'l': 0.0, 'r': 0.0}
    correct = {'l': 0, 'r': 0}
    with _evaluation_mode(model):
        for batch in loader:
            data = torch.as_tensor(batch['data'], device=device, dtype=dtype)
            if data.ndim != 4 or not torch.isfinite(data).all():
                raise ValueError('Expected finite images with NCHW layout')
            size = len(data)
            if not size:
                continue
            output = model(data)
            for task in ('l', 'r'):
                labels = _labels(batch[f'labels_{task}'], size, device)
                logits = output[f'logits_{task}']
                if logits.shape != (size, 10) or not torch.isfinite(logits).all():
                    raise ValueError('Expected finite (batch, 10) logits for both tasks')
                # Double accumulation avoids a batch-dependent float32 sum.
                loss[task] += F.cross_entropy(logits.double(), labels, reduction='sum').item()
                correct[task] += int((logits.argmax(dim=1) == labels).sum().item())
            count += size
    if not count:
        raise ValueError('Cannot evaluate an empty MultiMNIST loader')
    acc_l, acc_r = correct['l'] / count, correct['r'] / count
    return dict(count=count, CE_l=loss['l'] / count, CE_r=loss['r'] / count,
                acc_l=acc_l, acc_r=acc_r, mean_acc=(acc_l + acc_r) / 2,
                min_acc=min(acc_l, acc_r))


def save_multimnist_bundle(model, path, *, metadata=None):
    """Save a float32 MultiLeNet inference bundle into a new directory.

    ``metadata`` accepts JSON-compatible provenance/context, for example
    ``data_provenance`` and ``method_identity``. These two facts default to
    ``"unknown"``. The schema, architecture, input shape and image recipe are
    derived from the model and cannot be overridden by supplied metadata.
    This is an inference export, not a resumable training checkpoint.
    """
    if not isinstance(model, MultiLeNet):
        raise TypeError('Expected a MultiLeNet model')
    if any(value.dtype != torch.float32 for value in model.state_dict().values()
           if value.is_floating_point()):
        raise ValueError('MultiMNIST bundle schema 1 supports float32 models')
    details = dict(schema_version=1, architecture=model.architecture,
                   input_dim=list(model.input_dim), tasks=['l', 'r'],
                   output_keys=['logits_l', 'logits_r'], num_classes=10,
                   preprocessing='preserve_array_float32', input_layout='NCHW',
                   dtype='float32')
    extra = {} if metadata is None else dict(metadata)
    reserved = set(details) | {'weights_sha256'}
    if reserved.intersection(extra):
        raise ValueError('Supplied metadata must not override bundle schema fields')
    details.update(data_provenance='unknown', method_identity='unknown')
    details.update(extra)
    # Validate before creating output. JSON round-trip also snapshots mutable
    # caller metadata without retaining tensors, Path objects or fitted data.
    details = json.loads(json.dumps(details, allow_nan=False))
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    weights = path / 'weights.pt'
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, weights)
    details['weights_sha256'] = hashlib.sha256(weights.read_bytes()).hexdigest()
    (path / 'metadata.json').write_text(
        json.dumps(details, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return path


class MultiMNISTPredictor:
    """Inference-only MultiLeNet loaded independently of any dataset source.

    ``predict`` returns two float32 NumPy arrays of shape ``(N, 10)`` named
    ``logits_l`` and ``logits_r`` in input row order. Inputs must already have
    NCHW layout and the bundle's dimensions. Values are cast to float32 without
    scaling or resizing. ``evaluate`` consumes an explicitly supplied loader.
    """
    def __init__(self, metadata, network):
        self.metadata = metadata
        self.network = network

    @classmethod
    def load(cls, path, device='cpu'):
        """Load tensor-only weights on CPU before moving to the chosen device."""
        path = Path(path)
        metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
        if (metadata.get('schema_version') != 1
                or metadata.get('architecture') not in ('legacy', 'pmtl_2019', 'pmtl_2019_half', 'pmtl_2019_double')
                or metadata.get('dtype') != 'float32'
                or metadata.get('preprocessing') != 'preserve_array_float32'
                or metadata.get('input_layout') != 'NCHW'
                or metadata.get('tasks') != ['l', 'r']
                or metadata.get('output_keys') != ['logits_l', 'logits_r']
                or metadata.get('num_classes') != 10):
            raise ValueError('Unsupported MultiMNIST bundle schema or image recipe')
        weights = path / 'weights.pt'
        if hashlib.sha256(weights.read_bytes()).hexdigest() != metadata['weights_sha256']:
            raise ValueError('Bundle weights checksum mismatch')
        network = MultiLeNet(metadata['input_dim'], architecture=metadata['architecture']).float()
        state = torch.load(weights, map_location='cpu', weights_only=True)
        if any(value.dtype != torch.float32 for value in state.values()
               if value.is_floating_point()):
            raise ValueError('Bundle weights must be float32')
        network.load_state_dict(state, strict=True)
        network.to(device).eval()
        return cls(metadata, network)

    def predict(self, data, batch_size=128):
        """Predict float32 NumPy logits, retaining row order and all final rows."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        values = torch.as_tensor(data)
        expected = tuple(self.metadata['input_dim'])
        if values.ndim != 4 or tuple(values.shape[1:]) != expected or not len(values):
            raise ValueError(f'Expected nonempty images with shape (N, {expected})')
        values = values.to(dtype=torch.float32)
        if not torch.isfinite(values).all():
            raise ValueError('Images must produce finite float32 values')
        device, _ = _model_device_dtype(self.network)
        logits = {'logits_l': [], 'logits_r': []}
        with _evaluation_mode(self.network):
            for start in range(0, len(values), batch_size):
                output = self.network(values[start:start + batch_size].to(device))
                for key in logits:
                    logits[key].append(output[key].cpu())
        return {key: torch.cat(parts).numpy() for key, parts in logits.items()}

    def evaluate(self, loader):
        """Evaluate only the supplied rows, using the bundle's image recipe."""
        return evaluate_multimnist(self.network, loader)
