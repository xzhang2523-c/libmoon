"""New pilot paths: requested device, matched initialization, and saved-evidence audit."""
import numpy as np
import pytest
import torch

from scripts.benchmark_devices import digest, run_case
from scripts.report_devices import audit_record


@pytest.fixture(autouse=True)
def restore_torch_settings():
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    cudnn_benchmark = torch.backends.cudnn.benchmark
    yield
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
    torch.backends.cudnn.allow_tf32 = cudnn_tf32
    torch.backends.cudnn.benchmark = cudnn_benchmark


@pytest.mark.integration
@pytest.mark.parametrize('method', ['grad_ls', 'grad_epo', 'grad_pmgda', 'psl_ls'])
def test_paired_device_pilot_and_tamper_detection(method, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip('Paired device pilot requires CUDA')
    config = dict(threads=1, n_var=3, scales={'small':[4,4]}, psl_evaluation_points=4,
                  steps=2, warmup_steps=1, reference_points=101)
    loaded = []
    for device in ('cpu', 'cuda'):
        record = run_case(tmp_path, method, 'small', 0, device, config)
        assert record['status'] == 'ok', record
        assert record['workflow_seconds'] >= record['solve_seconds'] > 0
        assert record['observed_devices'] == [device]
        folder = tmp_path / 'runs' / method / 'small' / 'seed-0' / device
        _, arrays = audit_record(folder, config, digest(config), [method, 'small', 0, device])
        loaded.append(arrays)
    np.testing.assert_array_equal(loaded[0]['initial'], loaded[1]['initial'])
    # Corrupt the saved GPU objectives: an audit must reject numerical evidence,
    # not merely accept a successful return code.
    loaded[1]['y'][0, 0] += 0.25
    np.savez_compressed(folder / 'arrays.npz', **loaded[1])
    with pytest.raises(AssertionError):
        audit_record(folder, config, digest(config), [method, 'small', 0, 'cuda'])
