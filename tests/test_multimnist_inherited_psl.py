import numpy as np
import pytest
import torch

from libmoon.solver.psl.multimnist_inherited_workflow import (
    MultiMNISTInheritedPSL, inherited_image_loss,
)


@pytest.mark.parametrize('method', ['cosmos', 'pbi'])
def test_inherited_values_and_gradients_against_analytic_formula(method):
    loss = torch.tensor([[1.2, .7], [.9, 1.4]], dtype=torch.float64, requires_grad=True)
    prefs = torch.tensor([[.2, .8], [.6, .4]], dtype=torch.float64)
    actual = inherited_image_loss(loss, prefs, method)
    grad, = torch.autograd.grad(actual, loss)
    f, w = loss.detach().numpy(), prefs.numpy()
    u = w / np.linalg.norm(w, axis=1, keepdims=True)
    d = (f*u).sum(axis=1, keepdims=True)
    if method == 'cosmos':
        norm = np.linalg.norm(f, axis=1, keepdims=True)
        expected = d - 8*d/norm
        expected_grad = u - 8*(u/norm - d*f/norm**3)
    else:
        residual = f - d*u
        norm = np.linalg.norm(residual, axis=1, keepdims=True)
        expected = d + norm
        expected_grad = u + residual/norm
    np.testing.assert_allclose(actual.detach().numpy(), expected.mean(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad.numpy(), expected_grad/len(f), rtol=1e-12, atol=1e-12)


def test_cosmos_zero_vector_and_invalid_preferences_are_rejected():
    with pytest.raises(ValueError, match='zero loss vector'):
        inherited_image_loss(torch.zeros(1, 2), torch.tensor([[.5, .5]]), 'cosmos')
    with pytest.raises(ValueError, match='simplex'):
        inherited_image_loss(torch.ones(1, 2), torch.tensor([[.1, .1]]), 'pbi')


@pytest.mark.parametrize('method', ['cosmos', 'pbi'])
def test_training_boundary_and_cpu_predictor(method, tmp_path):
    torch.set_num_threads(1)
    images = torch.arange(4*36*36, dtype=torch.float32).reshape(4, 36, 36).remainder(256)
    labels = torch.tensor([[1,2], [3,4], [5,6], [7,8]])
    trainer = MultiMNISTInheritedPSL(method, 0, batch_size=4)
    trainer.train_batch(images, labels)
    path = tmp_path/'prefix.pt'
    trainer.save(path, context={'data':'fixed'})
    expected = trainer.train_batch(images, labels)
    state = trainer.state_dict()
    restored = MultiMNISTInheritedPSL.load(path, expected_context={'data':'fixed'})
    actual = restored.train_batch(images, labels)
    assert actual == expected
    for key, value in state['model'].items():
        assert torch.equal(value, restored.state_dict()['model'][key])
    for key, value in state['optimizer']['state'].items():
        for k, v in value.items():
            assert torch.equal(v, restored.state_dict()['optimizer']['state'][key][k])
    predictor = MultiMNISTInheritedPSL.load(path, inference_only=True)
    assert all(torch.isfinite(x).all() for x in predictor.logits(images, [.3,.7]))
    with pytest.raises(ValueError, match='context'):
        MultiMNISTInheritedPSL.load(path, expected_context={'data':'different'})


@pytest.mark.parametrize('method', ['cosmos', 'pbi'])
def test_mid_epoch_resume_keeps_order_and_condition_stream(method, tmp_path):
    torch.set_num_threads(1)
    images = torch.arange(6*36*36, dtype=torch.float32).reshape(6, 1, 36, 36).remainder(256)
    labels = torch.tensor([[1,2], [3,4], [5,6], [7,8], [9,0], [1,3]])
    rows = [dict(data=x, labels_l=int(y[0]), labels_r=int(y[1])) for x,y in zip(images,labels)]
    original = MultiMNISTInheritedPSL(method, 2, batch_size=4)
    original.train_dataset_step(rows)
    path = tmp_path/'epoch-prefix.pt'
    original.save(path, context={'rows':6})
    expected = original.train_dataset_step(rows)
    final = original.state_dict()
    resumed = MultiMNISTInheritedPSL.load(path, expected_context={'rows':6})
    actual = resumed.train_dataset_step(rows)
    restored = resumed.state_dict()
    assert actual == expected
    assert final['epochs'] == restored['epochs'] == 1
    assert final['cursor'] == restored['cursor'] == 0
    assert torch.equal(final['order_generator'], restored['order_generator'])
    assert torch.equal(final['rng']['numpy_keys'], restored['rng']['numpy_keys'])
    assert final['rng']['numpy_pos'] == restored['rng']['numpy_pos']
    for key, value in final['model'].items():
        assert torch.equal(value, restored['model'][key])
