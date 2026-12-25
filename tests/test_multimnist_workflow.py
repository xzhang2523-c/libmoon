"""CPU integration checks on generated files, not real-dataset performance evidence."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from libmoon.model.multimnist_predictor import MultiMNISTPredictor
from libmoon.solver.gradient.methods.base_solver import AggCore
from libmoon.solver.gradient.methods.core.core_mtl import GradBaseMTLSolver
from libmoon.solver.gradient.methods.core.core_solver import MGDAUBCore


@pytest.fixture
def data_file(tmp_path):
    rng = np.random.default_rng(72)
    path = tmp_path / 'multi_mnist.npz'
    np.savez(path, trainX=rng.random((5, 36, 36), dtype=np.float32),
             trainLabel=np.array([[1, 2], [3, 4], [5, 6], [7, 8], [0, 9]]),
             testX=rng.random((3, 36, 36), dtype=np.float32),
             testLabel=np.array([[0, 1], [2, 3], [4, 5]]))
    return path


@pytest.mark.parametrize('method', ['ls', 'shared-mgda'])
def test_file_to_training_evaluation_and_model_reload(data_file, tmp_path, method):
    prefs = torch.tensor([[0.5, 0.5]])
    core = AggCore(prefs, agg_name='ls') if method == 'ls' else MGDAUBCore()
    solver = GradBaseMTLSolver('mnist', 2, 1e-3, 1, core, prefs, data_root=data_file,
                              val_size=0, architecture='pmtl_2019', seed=6)
    initial = {name: value.clone() for name, value in solver.model_arr[0].state_dict().items()}
    observed = []
    # Capture the same-forward, pre-update losses to verify sample weighting.
    solver.model_arr[0].register_forward_hook(lambda module, inputs, output: observed.append((
        len(inputs[0]), {key: value.detach().clone() for key, value in output.items()})))
    order = []
    original = solver.train_loader.collate_fn
    def capture(samples):
        batch = original(samples)
        order.append(batch)
        return batch
    solver.train_loader.collate_fn = capture
    training = solver.solve()
    assert training['updates'] == 3 and training['epochs_completed'] == 1
    assert len(solver.dataset) == 5 and len(solver.test_loader.dataset) == 3
    expected = np.zeros(2)
    for (size, output), batch in zip(observed, order):
        for index, task in enumerate(('l', 'r')):
            expected[index] += torch.nn.functional.cross_entropy(
                output[f'logits_{task}'], batch[f'labels_{task}'], reduction='sum').item()
    np.testing.assert_allclose(training['loss'][0], expected / 5, rtol=1e-6)
    for prefix in ('shared.', 'private_left.', 'private_right.'):
        assert any(not torch.equal(initial[name], value) for name, value
                   in solver.model_arr[0].state_dict().items() if name.startswith(prefix))
    evaluation = solver.evaluate()['models'][0]
    assert evaluation['count'] == 3
    # Test evaluation must not depend on subsequently modified training rows.
    solver.dataset.X.fill_(99)
    assert solver.evaluate()['models'][0] == evaluation
    path = solver.save_model(tmp_path / method)
    loaded = MultiMNISTPredictor.load(path)
    expected_name = 'ls' if method == 'ls' else 'shared_parameter_mgda_legacy'
    assert loaded.metadata['method_identity'] == expected_name
    assert loaded.metadata['architecture'] == 'pmtl_2019'
    assert loaded.metadata['training']['updates'] == 3
    assert loaded.evaluate(solver.test_loader) == evaluation


def test_seed_pairs_initial_state_and_batch_order(data_file):
    prefs = torch.tensor([[0.5, 0.5]])
    solvers = [GradBaseMTLSolver('mnist', 2, 1e-3, 1, core, prefs, data_root=data_file,
                                val_size=0, architecture='pmtl_2019', seed=17)
               for core in (AggCore(prefs), MGDAUBCore())]
    for first, second in zip(solvers[0].model_arr[0].parameters(),
                             solvers[1].model_arr[0].parameters()):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    for first, second in zip(solvers[0].train_loader, solvers[1].train_loader):
        torch.testing.assert_close(first['labels_l'], second['labels_l'], rtol=0, atol=0)


def test_explicit_validation_and_disabled_evaluation_need_no_test_payload(tmp_path):
    path=tmp_path/'train-only.npz'
    np.savez(path,trainX=np.zeros((10,36,36),dtype=np.float32),trainLabel=np.zeros((10,2),dtype=np.int64))
    prefs=torch.tensor([[.5,.5]])
    validation=GradBaseMTLSolver('mnist',2,1e-3,1,AggCore(prefs),prefs,data_root=path,
        val_size=.2,evaluation_split='val',architecture='pmtl_2019',seed=0)
    assert len(validation.dataset)==8 and len(validation.test_loader.dataset)==2
    disabled=GradBaseMTLSolver('mnist',2,1e-3,1,AggCore(prefs),prefs,data_root=path,
        val_size=0,evaluation_split=None,architecture='pmtl_2019',seed=0)
    assert len(disabled.dataset)==10 and disabled.test_loader is None
    with pytest.raises(ValueError,match='evaluation loader'):disabled.evaluate()


def test_documented_example_runs_on_generated_file(data_file, tmp_path):
    script = Path(__file__).resolve().parents[1] / 'examples' / 'multimnist_workflow.py'
    spec = importlib.util.spec_from_file_location('multimnist_workflow', script)
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    output = tmp_path / 'workflow'
    result = workflow.run_workflow(data_file, output, epochs=1, batch_size=2)
    stored = json.loads((output / 'result.json').read_text(encoding='utf-8'))
    assert stored == result
    assert stored['reload_matches'] and stored['training']['updates'] == 3
    assert stored['data_provenance']['source_assertion'].startswith('user_supplied_file')
    with pytest.raises(FileExistsError):
        workflow.run_workflow(data_file, output)
