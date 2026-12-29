"""Offline FMOL fixtures, protocol checks and closed-form update oracles."""

import struct

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn.utils import parameters_to_vector

from libmoon.problem.federated import FMOL_PROBLEMS
from libmoon.problem.federated_data import ImageTasks
from libmoon.solver.federated import FederatedTrainer, _project, _weights
from libmoon.util import get_problem


def _idx(root, name, prefix, n, offset):
    path = root / name / "raw"
    path.mkdir(parents=True, exist_ok=True)
    labels = (np.arange(n, dtype=np.uint8) + offset) % 10
    images = np.broadcast_to(labels[:, None, None], (n, 28, 28)).tobytes()
    (path / f"{prefix}-labels-idx1-ubyte").write_bytes(struct.pack(">2I", 2049, n) + labels.tobytes())
    (path / f"{prefix}-images-idx3-ubyte").write_bytes(struct.pack(">4I", 2051, n, 28, 28) + images)


@pytest.mark.parametrize("name", FMOL_PROBLEMS)
def test_fmol_interface(name):
    p = get_problem(name.lower(), seed=45)
    assert p.n_obj == len(p.classes)
    before = torch.get_rng_state()
    model = p.build_model()
    assert torch.equal(before, torch.get_rng_state())
    x = torch.rand(3, *p.shape)
    y = torch.zeros(3, p.n_obj, dtype=torch.long)
    assert [z.shape[1] for z in model(x)] == list(p.classes)
    loss = p.losses(model, x, y)
    assert loss.shape == (p.n_obj,) and torch.isfinite(loss).all()
    loss.sum().backward()
    assert all(t.grad is not None for t in model.parameters())
    data = ImageTasks(x * 255., y)
    report = p.evaluate(model, data, batch_size=2)
    assert model.training
    np.testing.assert_allclose(report["loss"], loss.detach().numpy(), atol=1e-5)
    expected = [(out.argmax(1) == 0).float().mean().item() for out in model(x)]
    np.testing.assert_allclose(report["accuracy"], expected, atol=1e-6)


def test_digit_join_and_split(tmp_path):
    for name in ("MNIST", "FashionMNIST"):
        _idx(tmp_path, name, "train", 9, 0)
        _idx(tmp_path, name, "t10k", 3, 6)
    a = get_problem("FMOL-MULTIMNIST")
    train = a.load_data(tmp_path)
    x, y = train[4]
    assert x.shape == a.shape and y[0] == 4
    assert x[0, 0, 0] * 255 == y[0] and x[0, -1, -1] * 255 == y[1]
    assert len(a.load_data(tmp_path, "test")) == 3
    b = get_problem("FMOL-2MNIST-FMNIST")
    assert b.clients == 50 and b.local_steps == 50
    data = b.load_data(tmp_path, "test")
    for image, target in data:
        torch.testing.assert_close(image[:, 0, 0] * 255, target.float())
    assert (data.targets >= 6).all()
    assert torch.equal(data.targets, b.load_data(tmp_path, "test").targets)
    _idx(tmp_path, "FashionMNIST", "train", 4, 0)
    with pytest.raises(ValueError, match="same split"):
        b.load_data(tmp_path)
    (tmp_path / "MNIST/raw/train-labels-idx1-ubyte").write_bytes(bytes(8))
    with pytest.raises(ValueError, match="IDX"):
        a.load_data(tmp_path)


def test_cifar_fine_then_coarse(tmp_path):
    path = tmp_path / "cifar-100-binary"
    path.mkdir()
    p = get_problem("FMOL-CIFAR100")
    (path / "train.bin").write_bytes(bytes([12, 93]) + bytes([255]) * 3072)
    x, y = p.load_data(tmp_path)[0]
    assert x.shape == (3, 32, 32) and x.min() == 1
    assert y.tolist() == [93, 12] and p.mode == "iid"
    (path / "test.bin").write_bytes(bytes([23, 1]) + bytes(3072))
    with pytest.raises(ValueError, match="label"):
        p.load_data(tmp_path, "test")


def test_celeba_partition(tmp_path):
    path = tmp_path / "celeba"
    (path / "img_align_celeba").mkdir(parents=True)
    (path / "list_eval_partition.txt").write_text("a.jpg 0\nb.jpg 1\nc.jpg 2\n")
    rows = ["3", " ".join(f"A{i}" for i in range(40))]
    rows += [f"{letter}.jpg" + " 1 -1" * 20 for letter in "abc"]
    (path / "list_attr_celeba.txt").write_text("\n".join(rows))
    Image.new("RGB", (10, 10)).save(path / "img_align_celeba/c.jpg")
    p = get_problem("FMOL-CELEBA")
    assert len(p.load_data(tmp_path)) == 1
    test = p.load_data(tmp_path, "test")
    x, y = test[0]
    assert len(test) == 1 and x.shape == p.shape and y.tolist() == [1, 0] * 20


@pytest.mark.parametrize("mode", ["iid", "dirichlet"])
def test_partition(mode):
    p = get_problem("FMOL-MULTIMNIST", clients=9, partition=mode, alpha=0.01)
    y = torch.zeros(91, 2, dtype=torch.long)
    y[:, 0] = torch.arange(91) % 2
    parts = p.partition(y)
    assert len(parts) == 9 and min(map(len, parts)) >= 1
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(y)))
    for expected, repeat in zip(parts, p.partition(y)):
        np.testing.assert_array_equal(expected, repeat)
    if mode == "iid":
        assert max(map(len, parts)) - min(map(len, parts)) == 1


def test_simplex_weights():
    np.testing.assert_allclose(_project(np.array([-1., 0.4, 0.8])), [0, 0.3, 0.7])
    weights = _weights("exact", np.diag([1., 3.]), np.array([.5, .5]), .05)
    np.testing.assert_allclose(weights, [.75, .25], atol=1e-7)


class _Scalar(nn.Module):
    def __init__(self):
        super().__init__()
        self.x = nn.Parameter(torch.zeros(1))


class _Toy:
    seed, clients, n_obj, local_steps = 1, 2, 2, 1

    def partition(self, labels):
        return [[0], [1]]

    def losses(self, model, x, y):
        return 0.5 * (model.x - y[0]).square()


def test_dream_control_matrix_and_momentum():
    # Clients' target vectors are (1, 2) and (3, 6). First smoothed gradients
    # are (-.5,-1) and (-1.5,-3), with equal client means (-1,-2).
    train = ImageTasks(torch.zeros(2, 1), [[1, 2], [3, 6]])
    a = np.array([[1., .5], [0., 1.]])
    run = FederatedTrainer(_Toy(), train, model=_Scalar(), method="step", correction=a)
    np.testing.assert_allclose(run.step(), [.5, .5])
    torch.testing.assert_close(run.model.x, torch.tensor([2.]))
    torch.testing.assert_close(run.previous[:, 0], torch.tensor([-1., -2.]))
    torch.testing.assert_close(run.controls[:, :, 0], torch.tensor([[-.5, -1.], [.5, 1.]]))
    run.step()
    torch.testing.assert_close(run.previous[:, 0], torch.tensor([-.5, -2.]))
    torch.testing.assert_close(run.controls.mean(0), torch.zeros(2, 1), atol=1e-5, rtol=0)
    exact = FederatedTrainer(_Toy(), train, model=_Scalar())
    np.testing.assert_allclose(exact.step(), [1., 0.], atol=1e-6)
    torch.testing.assert_close(exact.model.x, torch.ones(1))
    step = FederatedTrainer(_Toy(), train, model=_Scalar(), method="step")
    step.step()
    np.testing.assert_allclose(step.step(), [.5375, .4625], atol=1e-6)
    avg = FederatedTrainer(_Toy(), train, model=_Scalar(), method="fedavg", weights=[.25, .75])
    avg.step()
    torch.testing.assert_close(avg.model.x, torch.tensor([.175]))


@pytest.mark.parametrize("method", ["exact", "step", "fedavg"])
def test_reproducible_training(method):
    p = get_problem("FMOL-MULTIMNIST", clients=2)
    data = ImageTasks(torch.randint(256, (6, *p.shape)), torch.arange(12).reshape(6, 2) % 10)
    runs = [FederatedTrainer(p, data, method=method, local_steps=2, batch_size=3) for _ in range(2)]
    before = parameters_to_vector(runs[0].model.parameters()).detach().clone()
    for run in runs:
        assert run.step().sum() == pytest.approx(1)
    x, y = [parameters_to_vector(r.model.parameters()) for r in runs]
    assert not torch.equal(before, x)
    torch.testing.assert_close(x, y)


@pytest.mark.parametrize("name", ["FMOL-CIFAR100", "FMOL-CELEBA", "FMOL-2MNIST-FMNIST"])
def test_one_round_all_heads(name):
    p = get_problem(name, clients=2)
    y = torch.randint(2, (4, p.n_obj))
    data = ImageTasks(torch.randint(256, (4, *p.shape)), y)
    runner = FederatedTrainer(p, data, method="step", local_steps=1, batch_size=2)
    assert runner.step().sum() == pytest.approx(1)
    report = p.evaluate(runner.model, data)
    assert len(report["loss"]) == p.n_obj and np.isfinite(report["loss"]).all()


def test_invalid_fmol():
    for option in (dict(n_obj=3), dict(normalize=True), dict(n_var=1), dict(seed=-1),
                   dict(clients=0), dict(partition="other"), dict(alpha=0)):
        with pytest.raises(ValueError):
            get_problem("FMOL-MULTIMNIST", **option)
    p = get_problem("FMOL-MULTIMNIST", clients=2)
    with pytest.raises(ValueError):
        p.partition(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        p.load_data(".", "val")
    data = ImageTasks(torch.zeros(2, 1), [[1, 2], [3, 6]])
    for kwargs in (dict(method="other"), dict(gamma=2), dict(weights=[1, 1]),
                   dict(correction=np.eye(3)), dict(method="fedavg", correction=np.eye(2))):
        with pytest.raises(ValueError):
            FederatedTrainer(p, data, **kwargs)
