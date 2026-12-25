"""Regression checks for contracts that differed between the two checkouts."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from libmoon.problem.synthetic.vlmop import VLMOP1
from libmoon.solver.gradient.methods.base_solver import GradAggSolver
from libmoon.util.prefs import get_prefs, get_uniform_pref, get_random_prefs


def test_importing_benchmark_does_not_hide_gpu_from_subsequent_processes():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0')
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c',
        "import os; import scripts.benchmark_vlmop1; "
        "assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'"],
        cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_benchmark_restores_callers_torch_settings(tmp_path):
    from scripts.benchmark_vlmop1 import run_one
    before = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        torch.set_default_dtype(torch.float64)
        config = dict(n_var=3, solutions=4, batch_size=4, steps=2, gradient_lr=.01,
                      psl_lr=.001, preference_epsilon=.01, reference_points=101,
                      hv_reference=[1.1, 1.1], checkpoint_interval=1)
        assert run_one('grad_ls', 0, config, tmp_path)['status'] == 'ok'
        assert not torch.are_deterministic_algorithms_enabled()
        assert torch.get_default_dtype() == torch.float64
        with pytest.raises(ValueError, match='mix protocols'):
            run_one('grad_ls', 0, dict(config, steps=3), tmp_path)
        assert not torch.are_deterministic_algorithms_enabled()
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.use_deterministic_algorithms(before)
        torch.set_default_dtype(torch.float32)


def test_history_timing_has_exact_step_correspondence():
    problem = VLMOP1(3)
    prefs = get_prefs(4, clip_eps=.1)
    initial = torch.full((4, 3), .6)
    pre = GradAggSolver(problem, prefs, n_epoch=4, tol=0)
    post = GradAggSolver(problem, prefs, n_epoch=4, tol=0)
    post.history_timing = 'post_update'
    a, b = pre.solve(initial), post.solve(initial)
    np.testing.assert_array_equal(a['x'], b['x'])
    np.testing.assert_array_equal(a['y_history'][0], problem.evaluate(initial))
    np.testing.assert_array_equal(a['y_history'][1:], b['y_history'][:-1])
    np.testing.assert_array_equal(b['y_history'][-1], b['y'])


def test_preference_compatibility_names_preserve_singleton_batch():
    torch.testing.assert_close(get_uniform_pref(4), get_prefs(4))
    assert get_random_prefs(1, 3).shape == (1, 3)


def test_umod_adaptation_near_endpoint_keeps_scalarization_finite(tmp_path):
    from scripts.benchmark_vlmop1 import run_one
    config = dict(n_var=10, solutions=4, batch_size=4, steps=3, gradient_lr=.01,
                  psl_lr=.001, preference_epsilon=.001, reference_points=101,
                  hv_reference=[1.1, 1.1], checkpoint_interval=1,
                  umod_interval=1, umod_fit_steps=2, umod_adjust_steps=2)
    result = run_one('grad_umod', 0, config, tmp_path)
    assert result['status'] == 'ok', result
    assert [row['step'] for row in result['history']] == [0, 1, 2, 3]
