import copy
import numpy as np
import pytest
import torch
from libmoon.metrics.prediction import compare_logits, assert_logits_close
from libmoon.model.lora_model import TabularLoRANetwork


@pytest.fixture
def full_precision_cuda():
    previous = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous[0])
        torch.backends.cuda.matmul.allow_tf32 = previous[1]
        torch.backends.cudnn.allow_tf32 = previous[2]


def test_comparison_boundary_and_negative_controls():
    assert compare_logits([1e-5], [0.])['passed']
    for value in (1.01e-5, .001, .1):
        with pytest.raises(AssertionError):
            assert_logits_close([value], [0.])
    assert not compare_logits([1., -1.], [-1., 1.])['passed']


def test_threshold_flip_is_visible_even_inside_numeric_tolerance():
    report = compare_logits([1e-6], [-1e-6])
    assert report['passed'] and report['label_changes'] == 1
    assert report['max_probability_error'] < 1e-6
    assert compare_logits([0.], [0.])['label_changes'] == 0


@pytest.mark.parametrize('a,b', [([], []), ([1], [[1]]), ([np.nan], [0]), ([0], [np.inf])])
def test_invalid_comparisons_are_not_broadcast(a, b):
    with pytest.raises(ValueError):
        compare_logits(a, b)


@pytest.mark.parametrize('seed', [21, 22, 23])
@pytest.mark.parametrize('scale', [.01, 1., 10.])
def test_independent_synthetic_network_cpu_cuda(seed, scale, full_precision_cuda):
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    torch.manual_seed(seed)
    cpu = TabularLoRANetwork(31).eval()
    gpu = copy.deepcopy(cpu).cuda().eval()
    x = torch.randn(259, 31) * scale
    with torch.no_grad():
        for batch in (32, 128):
            for p in (.01, .5, .99):
                pref = torch.tensor([p, 1-p])
                a = torch.cat([cpu(v, pref)['logits'] for v in x.split(batch)]).numpy()
                b = torch.cat([gpu(v.cuda(), pref.cuda())['logits'].cpu() for v in x.split(batch)]).numpy()
                assert_logits_close(a, b)
