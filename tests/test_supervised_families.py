import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from libmoon.model.riverflow import (RiverFlowModel, RiverFlowTrainer, regression_losses,
    evaluate_regression, save_riverflow_bundle, load_riverflow_bundle)
from libmoon.problem.mtl.loaders.supervised_families import (
    MultiFashionRows, RegressionRows, load_multifashion_training, load_rf1_training, RF1_TARGETS)


@pytest.mark.parametrize('scale', [1., 100., 10000.])
def test_regression_cagrad_independent_socp(scale):
    import cvxpy as cp
    from libmoon.model.riverflow_cagrad import RegressionCAGradCore
    j = torch.randn(8, 64) * scale
    core = RegressionCAGradCore(8)
    actual = core.get_gradient(j).double().numpy()
    a = j.double().numpy()
    gram = a @ a.T
    c = .5 * np.sqrt(gram.mean() + 1e-8) + 1e-8
    w = cp.Variable(8)
    normalization = max(float(np.linalg.norm(a)), 1.)
    b = a / normalization
    problem = cp.Problem(cp.Minimize(cp.sum(cp.multiply(b.mean(0), b.T @ w))
        + (c / normalization) * cp.norm(cp.hstack([b.T @ w, 1e-4 / normalization]), 2)),
        [w >= 0, cp.sum(w) == 1])
    problem.solve(solver='ECOS', abstol=1e-10, reltol=1e-10, feastol=1e-10, max_iters=100)
    assert problem.status == 'optimal'
    weighted = w.value @ a
    expected = 8 * (a.mean(0) + c / (np.linalg.norm(weighted) + 1e-8) * weighted) / 1.25
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) <= 2e-5
    assert core.last_diagnostics['normalized_dual_gap'] <= 1e-7


def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize('protocol', [2, 4])
def test_training_only_pickle(tmp_path, protocol):
    x = np.arange(4 * 1296, dtype=np.uint16).reshape(4, 36, 36)
    y = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
    # Test arrays deliberately violate the label and shape schema: they must
    # never be materialized or validated as training values.
    path = tmp_path / 'multi_fashion.pickle'
    path.write_bytes(pickle.dumps((x, y, np.array([np.nan]), np.array([np.nan])), protocol=protocol))
    actual, labels, meta = load_multifashion_training(path, expected_rows=None)
    np.testing.assert_array_equal(actual[:, 0], x)
    np.testing.assert_array_equal(labels, y)
    assert meta['official_test_arrays_skipped'] == 2
    assert meta['official_test_arrays_constructed'] is False
    assert len(MultiFashionRows(actual, labels)) == 4


def test_training_only_npz_and_reject_objects(tmp_path):
    path = tmp_path / 'data.npz'
    np.savez(path, trainX=np.zeros((3, 36, 36)), trainLabel=np.zeros((3, 2), dtype='int64'),
             testX=np.array([object()], dtype=object))
    x, _, _ = load_multifashion_training(path, expected_rows=None)
    assert len(x) == 3
    bad = tmp_path / 'bad.pickle'
    bad.write_bytes(pickle.dumps(Path('/tmp'), protocol=4))
    with pytest.raises(pickle.UnpicklingError):
        load_multifashion_training(bad, expected_rows=None)


def test_rf1_missing_and_source_split(tmp_path):
    names = [f'x{i}' for i in range(64)] + list(RF1_TARGETS)
    rows = []
    for i in range(12):
        v = [str(i + j / 100) for j in range(72)]
        if i == 3:
            v[0] = '?'
        rows.append(','.join(v))
    path = tmp_path / 'rf1.arff'
    path.write_text('@relation rf1\n' + '\n'.join('@attribute ' + n + ' numeric' for n in names)
                    + '\n@data\n' + '\n'.join(rows), encoding='utf-8')
    actual = load_rf1_training(path, expected_rows=12)
    expected = np.delete(np.arange(12), 3)[np.random.RandomState(42).permutation(11)[4:]]
    np.testing.assert_array_equal(actual.source_indices, expected)
    assert actual.metadata['missing_rows_removed'] == 1
    assert actual.metadata['reserved_rows'] == 4
    np.testing.assert_array_equal(actual.x[:, 0].numpy(), expected.astype(np.float32))


def test_active_author_forward_gradient():
    path = Path(__file__).parent / 'fixtures' / 'riverflow' / 'author_model_fnn.py'
    spec = importlib.util.spec_from_file_location('rf1_author_model', path)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    original = author.RegressionModel(64, 8)
    ours = RiverFlowModel()
    ours.layers.load_state_dict(original.layers.state_dict())
    x, y = torch.randn(17, 64), torch.rand(17, 8) + .2
    assert torch.equal(ours(x), original(x))
    assert sum(p.numel() for p in ours.parameters()) == 2816
    assert sum(p.numel() for p in original.parameters()) == 6896
    original_loss = author.RegressionTrain(original)(x, y)
    actual_loss = regression_losses(ours, x, y)
    assert torch.equal(actual_loss, original_loss)
    actual_loss.sum().backward()
    original_loss.sum().backward()
    for a, b in zip(ours.layers.parameters(), original.layers.parameters()):
        assert torch.equal(a.grad, b.grad)
    assert all(p.grad is None for n, p in original.named_parameters() if n.startswith('task_'))


@pytest.mark.parametrize('method', ['pcgrad', 'cagrad'])
def test_rf1_aggregated_step_matches_previous_backward_without_redundant_pass(method, monkeypatch):
    generator = torch.Generator().manual_seed(918)
    x = torch.randn(13, 64, generator=generator)
    y = torch.randn(13, 8, generator=generator)
    reference = RiverFlowTrainer(method, 7, batch_size=13)
    actual = RiverFlowTrainer(method, 7, batch_size=13)

    # Reproduce the previous path as an independent same-state reference.
    reference.optimizer.zero_grad(set_to_none=True)
    params = list(reference.model.parameters())
    losses = regression_losses(reference.model, x, y)
    rows = [torch.autograd.grad(loss, params, retain_graph=True) for loss in losses]
    jacobian = torch.stack([torch.cat([g.detach().reshape(-1) for g in row]) for row in rows])
    direction = reference.core.get_gradient(jacobian)
    losses.sum().backward()
    offset = 0
    for parameter in params:
        size = parameter.numel()
        parameter.grad = direction[offset:offset + size].reshape_as(parameter).clone()
        offset += size
    reference.optimizer.step()

    observed = {}
    aggregate = actual.core.get_gradient
    def record_direction(jacobian):
        result = aggregate(jacobian)
        observed['direction'] = result.detach().clone()
        return result
    monkeypatch.setattr(actual.core, 'get_gradient', record_direction)
    # The task-wise autograd.grad calls remain; an extra Tensor.backward would
    # repeat work after the aggregated gradient has already been calculated.
    monkeypatch.setattr(torch.Tensor, 'backward', lambda *a, **k: pytest.fail('redundant backward'))
    actual.step(x, y)
    assert torch.equal(observed['direction'], direction)
    for old, new in zip(params, actual.model.parameters()):
        assert torch.equal(old.grad, new.grad)
        assert torch.equal(old, new)
    equal(reference.core.state_dict(), actual.core.state_dict())


@pytest.mark.parametrize('method', ['ls', 'mgda', 'pcgrad', 'famo', 'fairgrad', 'cagrad', 'nashmtl', 'sdmgrad'])
def test_complete_resume_and_bundle(tmp_path, method):
    gen = np.random.default_rng(900)
    rows = RegressionRows.from_arrays(gen.normal(size=(35, 64)), gen.uniform(.2, 2, (35, 8)))
    trainer = RiverFlowTrainer(method, 31, batch_size=16)
    first = trainer.train_epoch(rows)
    context = dict(data='fixture')
    trainer.save_checkpoint(tmp_path / 'epoch1.pt', context=context)
    second = trainer.train_epoch(rows)
    expected = trainer.state_dict(context)
    restored = RiverFlowTrainer(method, 31, batch_size=16)
    restored.load_checkpoint(tmp_path / 'epoch1.pt', expected_context=context)
    repeated = restored.train_epoch(rows)
    equal(expected, restored.state_dict(context))
    assert first['new_updates'] == second['new_updates'] == 3
    assert repeated['batch_order_sha256'] == second['batch_order_sha256']
    if method == 'sdmgrad':
        assert second['auxiliary_order_sha256'] == repeated['auxiliary_order_sha256']
        assert trainer.sample_visits == 210
    else:
        assert trainer.sample_visits == 70
    with pytest.raises(FileExistsError):
        trainer.save_checkpoint(tmp_path / 'epoch1.pt', context=context)
    save_riverflow_bundle(trainer.model, tmp_path / 'bundle', metadata=context)
    loaded, metadata = load_riverflow_bundle(tmp_path / 'bundle')
    assert metadata['metadata'] == context
    assert torch.equal(loaded(rows.x), trainer.model(rows.x))
    # FP32 GEMM can round differently for full and partial batches. Check the
    # evaluator's exact input order and independently reduce its realized
    # predictions in NumPy float64, retaining the strict accumulation tolerance.
    observed_inputs, observed_predictions = [], []
    def observe(module, inputs, output):
        observed_inputs.append(inputs[0].detach().cpu().numpy().copy())
        observed_predictions.append(output.detach().double().cpu().numpy().copy())
    handle = loaded.register_forward_hook(observe)
    try:
        actual = evaluate_regression(loaded, rows, batch_size=13)
    finally:
        handle.remove()
    np.testing.assert_array_equal(np.concatenate(observed_inputs), rows.x.numpy())
    assert [len(batch) for batch in observed_predictions] == [13, 13, 9]
    expected_mse = ((np.concatenate(observed_predictions) - rows.y.double().numpy())**2).mean(0)
    np.testing.assert_allclose(actual['MSE'], expected_mse, atol=1e-12, rtol=1e-12)
    assert actual['count'] == len(rows)
    broken = RiverFlowTrainer(method, 31, batch_size=17)
    with pytest.raises(ValueError, match='config'):
        broken.load_checkpoint(tmp_path / 'epoch1.pt', expected_context=context)
