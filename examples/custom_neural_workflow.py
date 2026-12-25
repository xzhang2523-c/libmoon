"""A user-owned three-task network using LibMOON's existing public cores.

Copy this file outside the checkout after installing LibMOON. It defines the
model, positive regression losses and CPU loop locally; no library registry
or image trainer is modified. Generated data illustrate the interface only.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from libmoon.solver.gradient import FAMOCore, MGDAUBCore


class UserNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(7, 12), nn.Tanh())
        self.heads = nn.ModuleList([nn.Linear(12, 1) for _ in range(3)])

    def forward(self, x):
        z = self.shared(x)
        return torch.cat([head(z) for head in self.heads], dim=1)


def demo_data():
    """Fixed local generator; this is not a real-data performance benchmark."""
    g = torch.Generator().manual_seed(174)
    x = torch.randn(133, 7, generator=g)
    y = torch.stack((x[:, 0]+.3*x[:, 1], x[:, 2].sin()-x[:, 0],
                     x[:, 3]*x[:, 4]+.2*x[:, 0]), dim=1)
    return dict(train_x=x[:101], train_y=y[:101], dev_x=x[101:], dev_y=y[101:])


def load_data(path=None):
    if path is None: return demo_data()
    with np.load(path, allow_pickle=False) as values:
        data = {k: torch.tensor(values[k], dtype=torch.float32)
                for k in ('train_x', 'train_y', 'dev_x', 'dev_y')}
    for split in ('train', 'dev'):
        x, y = data[split+'_x'], data[split+'_y']
        if x.ndim != 2 or x.shape[1] != 7 or y.shape != (len(x), 3) or not len(x):
            raise ValueError('This user model requires nonempty N x 7 inputs and N x 3 targets')
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError('Finite regression data required')
    return data


def data_identity(data):
    h = hashlib.sha256()
    for key in sorted(data):
        a = data[key].numpy()
        h.update(key.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def task_losses(model, x, y):
    # The .05 floor is part of FAMO's loss/state definition: with zero lower
    # bounds it changes effective weights and log progress. It preserves each
    # MSE derivative, but is not a neutral transformation of the FAMO update.
    return (model(x)-y).square().mean(dim=0)+.05


def shared_jacobian(losses, parameters):
    rows = [torch.autograd.grad(value, parameters, retain_graph=True) for value in losses]
    return torch.stack([torch.cat([g.detach().reshape(-1) for g in row]) for row in rows])


def runtime_signature():
    return dict(torch=str(torch.__version__), numpy=np.__version__)


class UserLoop:
    """Example state owned by the user's program, not a new product algorithm."""
    def __init__(self, method='mgda', seed=0, batch_size=24):
        if method not in ('mgda', 'famo') or batch_size < 1:
            raise ValueError('Select mgda/famo and a positive batch size')
        self.config = dict(method=method, seed=seed, batch_size=batch_size,
                           architecture='user_7_12_3heads.v1', learning_rate=.002,
                           gradient_space='shared_parameters', private_heads='weighted_own_loss')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = UserNetwork().float().cpu()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=.002)
        self.core = MGDAUBCore() if method == 'mgda' else FAMOCore(3, device='cpu')
        self.generator = torch.Generator().manual_seed(seed+11)
        self.epochs = self.updates = self.sample_visits = self.jacobian_calls = 0
        self.history = []
        self.at_boundary = True
        self.data_digest = None

    def step(self, x, y):
        self.at_boundary = False
        self.model.train(); self.optimizer.zero_grad(set_to_none=True)
        losses = task_losses(self.model, x, y)
        shared = list(self.model.shared.parameters())
        if self.config['method'] == 'famo':
            self.core.backward(losses, shared_parameters=shared)
        else:
            j = shared_jacobian(losses, shared)
            self.jacobian_calls += 1
            alpha = self.core.get_alpha(j, losses.detach(), 0).detach().to(losses)
            (alpha*losses).sum().backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in self.model.parameters()):
            raise FloatingPointError('Missing or nonfinite user-model gradient')
        self.optimizer.step()
        if self.config['method'] == 'famo':
            with torch.no_grad(): after = task_losses(self.model, x, y)
            self.core.update(after)
        self.updates += 1; self.sample_visits += len(x)
        return losses.detach()

    def train_epoch(self, data):
        if not self.at_boundary:
            raise RuntimeError('Restore a complete epoch before continuing')
        digest = data_identity(data)
        if self.data_digest is not None and digest != self.data_digest:
            raise ValueError('User data changed after the saved boundary')
        self.data_digest = digest
        self.at_boundary = False
        order = torch.randperm(len(data['train_x']), generator=self.generator)
        total = torch.zeros(3, dtype=torch.float64)
        for ids in order.split(self.config['batch_size']):
            loss = self.step(data['train_x'][ids], data['train_y'][ids])
            total += len(ids)*loss.double()
        self.epochs += 1
        self.history.append(dict(epoch=self.epochs, task_losses=(total/len(order)).tolist()))
        self.at_boundary = True

    def state_dict(self):
        if not self.at_boundary:
            raise RuntimeError('Checkpoints require a completed model/method epoch')
        return copy.deepcopy(dict(schema='libmoon.user_neural_example.v1', config=self.config,
            model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
            method=self.core.state_dict() if self.config['method'] == 'famo' else None,
            shuffle_rng=self.generator.get_state(), epochs=self.epochs, updates=self.updates,
            sample_visits=self.sample_visits, jacobian_calls=self.jacobian_calls,
            history=self.history, data_digest=self.data_digest,
            runtime=runtime_signature()))

    def load_state_dict(self, state):
        if state['schema'] != 'libmoon.user_neural_example.v1' or state['config'] != self.config:
            raise ValueError('User-loop checkpoint configuration differs')
        if state['runtime'] != runtime_signature():
            raise ValueError('Example recovery requires the recorded CPU numerical stack')
        # Optimizer loading may retain references to supplied moment tensors.
        state = copy.deepcopy(state)
        self.model.load_state_dict(state['model'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        if self.config['method'] == 'famo': self.core.load_state_dict(state['method'])
        self.generator.set_state(state['shuffle_rng'])
        for key in ('epochs', 'updates', 'sample_visits', 'jacobian_calls', 'data_digest'):
            setattr(self, key, state[key])
        self.history = copy.deepcopy(state['history']); self.at_boundary = True

    def predict(self, x):
        previous = self.model.training; self.model.eval()
        try:
            with torch.no_grad(): return self.model(x).numpy()
        finally: self.model.train(previous)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['mgda', 'famo'], default='mgda')
    p.add_argument('--epochs', type=int, default=3, help='Additional complete epochs')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data', type=Path, help='Optional user NPZ with train/dev arrays')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--consume', type=Path, help='Inference-only model bundle from this example')
    p.add_argument('--inputs', type=Path, help='Inference NPZ: x and optional y; no training data needed')
    a = p.parse_args()
    if a.epochs < 0: p.error('epochs must be nonnegative')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    a.output.mkdir(parents=True, exist_ok=False)
    if a.consume:
        if a.checkpoint: p.error('consume and checkpoint are mutually exclusive')
        if a.data: p.error('consume uses --inputs, without training data')
        bundle = torch.load(a.consume, map_location='cpu', weights_only=True)
        if bundle['architecture'] != 'user_7_12_3heads.v1': raise ValueError('Model architecture differs')
        model = UserNetwork().float().cpu()
        model.load_state_dict(bundle['model'], strict=True); model.eval()
        if a.inputs:
            with np.load(a.inputs, allow_pickle=False) as values:
                x = torch.tensor(values['x'], dtype=torch.float32)
                y = values['y'] if 'y' in values else None
        else:
            demo = demo_data(); x = demo['dev_x']; y = demo['dev_y'].numpy()
        if x.ndim != 2 or x.shape[1] != 7 or not torch.isfinite(x).all():
            raise ValueError('Finite N x 7 prediction inputs required')
        with torch.no_grad(): prediction = model(x).numpy()
        executed = 0
    else:
        if a.inputs: p.error('inputs is for inference-only consumption')
        data = load_data(a.data); loop = UserLoop(a.method)
        if a.checkpoint:
            loop.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=True))
        before = loop.updates
        for _ in range(a.epochs): loop.train_epoch(data)
        executed = loop.updates-before
        torch.save(loop.state_dict(), a.output/'checkpoint.pt')
        torch.save(dict(architecture=loop.config['architecture'], trained_with=a.method,
                        model=loop.model.state_dict()),
                   a.output/'model.pt')
        prediction = loop.predict(data['dev_x']); y = data['dev_y'].numpy()
    np.savez(a.output/'predictions.npz', prediction=prediction)
    if y is not None and (y.shape != prediction.shape or not np.isfinite(y).all()):
        raise ValueError('Optional prediction targets must match the N x 3 finite outputs')
    metrics = None if y is None else ((prediction-y)**2).mean(axis=0).tolist()
    result = dict(method=bundle.get('trained_with') if a.consume else a.method,
        model_updates_this_process=executed,
        total_updates=None if a.consume else loop.updates, epochs=None if a.consume else loop.epochs,
        task_MSE=metrics, device='cpu', task_jacobian_calls=0 if a.consume else loop.jacobian_calls,
        generated_example_data=(a.inputs is None if a.consume else a.data is None),
        performance_benchmark=False)
    (a.output/'result.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result))


if __name__ == '__main__': main()
