"""Run tests and examples outside the checkout against an already installed wheel.

Usage: python scripts/validate_distribution.py --output-dir build/validation/wheel
Optional --data-root supplies CSV fixtures and runs the three tabular examples.
Use --morl-only with the installed morl-gpils extra for the required CPU lifecycles.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from xml.etree import ElementTree


MORL_TESTS = (
    'tests/test_morl_ppo.py::test_real_simulator_partial_episode_recovery_and_policy_reload',
    'tests/test_pgmorl_ppo.py::test_three_objective_restore_budget_and_evaluation_randomness',
    'tests/test_morl_runner_training_contract.py::test_pgmorl_warmup_evolution_and_iteration_boundary_recovery',
    'tests/test_morl_runner_training_contract.py::test_morld_full_loop_and_interrupted_native_exchange_recovery',
    'tests/test_morl_runner_state_contract.py::test_capql_cli_real_transitions_evaluation_and_resume',
    'tests/test_capql_evaluation_lifecycle.py::test_evaluation_preserves_next_update_after_success_and_failure[cpu]',
    'tests/test_gpils_workflow.py::test_real_gpils_nonper_boundary_and_counted_evaluation',
    'tests/test_gpils_workflow.py::test_per_matches_native_outer_iteration_and_fresh_process_recovery',
)


def copy_published_tests(root, destination):
    """Copy the distribution's test scope without changing the source suite.

    MANIFEST.in explicitly excludes tests for historical solver families that
    are absent from the wheel. Apply those same file exclusions to this external
    harness; importing every checkout test would test unpublished modules.
    Fixtures and conftest.py remain available to every retained test.
    """
    root, destination = Path(root), Path(destination)
    source = root / 'tests'
    excluded = set()
    for line in (root / 'MANIFEST.in').read_text(encoding='utf-8').splitlines():
        fields = shlex.split(line, comments=True)
        if fields and fields[0] == 'exclude':
            excluded.update(name.removeprefix('tests/') for name in fields[1:]
                            if name.startswith('tests/'))
    # The package scope uses explicit test paths, not import-error-based skips.
    if any('*' in name or '?' in name or '[' in name or '..' in Path(name).parts
           for name in excluded):
        raise ValueError('Installed test exclusions must be explicit paths within tests/')

    def ignore(directory, names):
        relative = Path(directory).relative_to(source)
        return [name for name in names if name == '__pycache__'
                or (relative / name).as_posix() in excluded]

    present = sorted(name for name in excluded if (source / name).is_file())
    shutil.copytree(source, destination, ignore=ignore)
    return dict(policy='published source-distribution tests; explicit MANIFEST.in exclusions',
                declared_exclusions=sorted(excluded), excluded_existing_files=present,
                copied_test_files=len(list(destination.rglob('test_*.py'))),
                source_test_files_unchanged=True)


def require_morl_results(report):
    cases = list(ElementTree.parse(report).iter('testcase'))
    expected = sorted(node.rsplit('::', 1)[1] for node in MORL_TESTS)
    passed = sorted(case.attrib['name'] for case in cases
                    if all(case.find(tag) is None for tag in ('failure', 'error', 'skipped')))
    if len(cases) != len(expected) or passed != expected:
        raise RuntimeError(f'Required MORL tests did not pass: {sorted(set(expected) - set(passed))}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=Path('build/validation/wheel'))
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--with-mobo', action='store_true')
    parser.add_argument('--require-cuda', action='store_true', help='Fail instead of accepting CUDA skips')
    parser.add_argument('--morl-only', action='store_true', help='Require the installed CPU MORL lifecycle tests')
    args = parser.parse_args()
    if args.morl_only and (args.data_root is not None or args.with_mobo or args.require_cuda):
        parser.error('--morl-only is a standalone CPU check')
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.update(PYTHONNOUSERSITE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg')
    checkout_data = root / 'libmoon' / 'problem' / 'mtl' / 'mtl_data'
    if args.data_root is not None:
        env['LIBMOON_TEST_TABULAR_DATA_ROOT'] = str(args.data_root.resolve())
    elif any(checkout_data.glob('*/*.csv')):
        env.setdefault('LIBMOON_TEST_TABULAR_DATA_ROOT', str(checkout_data))
    if args.morl_only:
        env.pop('LIBMOON_LIFECYCLE_BOUNDARIES', None)
        env.update(CUDA_VISIBLE_DEVICES='-1', MUJOCO_GL='disable',
                   LIBMOON_LIFECYCLE_RECEIPTS=str(output / 'capql-receipts'))
    with tempfile.TemporaryDirectory(prefix='libmoon-wheel-') as temp:
        temp = Path(temp)
        scope = copy_published_tests(root, temp / 'tests')
        (output / 'installed-test-scope.json').write_text(
            json.dumps(scope, indent=2) + '\n', encoding='utf-8')
        shutil.copytree(root / 'examples', temp / 'examples')
        shutil.copytree(root / 'scripts', temp / 'scripts', ignore=shutil.ignore_patterns('__pycache__'))
        # Benchmark tests read the published reports, figures and run arrays
        # relative to the test tree. These fixtures stay outside the wheel.
        if not args.morl_only:
            shutil.copytree(root / 'results', temp / 'results')
        shutil.copy2(root / 'pytest.ini', temp / 'pytest.ini')
        # Runner tests read both protocols during collection. Keep these
        # fixtures in the external test harness, not in the installed wheel.
        (temp / 'docs').mkdir()
        for name in ('evaluation_protocol.json', 'many_objective_protocol.json'):
            shutil.copy2(root / 'docs' / name, temp / 'docs' / name)
        probe = subprocess.check_output([sys.executable, '-I', '-c',
            'import json, libmoon; print(json.dumps({"libmoon": libmoon.__file__}))'], cwd=temp, env=env, text=True)
        origin = Path(json.loads(probe)['libmoon']).resolve()
        if origin.is_relative_to(root / 'libmoon'):
            raise RuntimeError(f'Tests would import source instead of wheel: {origin}')
        (output / 'import-origin.json').write_text(probe, encoding='utf-8')
        if args.require_cuda:
            gpu_probe = subprocess.check_output([sys.executable, '-I', '-c',
                "import json, torch; assert torch.cuda.is_available(), 'CUDA unavailable in this environment'; "
                "x=torch.ones(32,32,device='cuda',requires_grad=True); x.square().sum().backward(); torch.cuda.synchronize(); "
                "print(json.dumps(dict(torch=torch.__version__, runtime=torch.version.cuda, "
                "device=torch.cuda.get_device_name(0), gradient_ok=bool((x.grad==2).all()))))"],
                cwd=temp, env=env, text=True)
            (output / 'cuda-probe.json').write_text(gpu_probe, encoding='utf-8')
        def run(label, *arguments):
            with (output / (label + '.log')).open('w', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-I', *map(str, arguments)], cwd=temp, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f'PASS {label}', flush=True)
        run('pip-check', '-m', 'pip', 'check')
        if args.morl_only:
            run('morl-dependencies', '-c', 'import cdd, gymnasium, mujoco, mo_gymnasium, morl_baselines')
        # Repository scripts are part of the benchmark test harness, while
        # libmoon itself must resolve exclusively to the installed wheel.
        env['PYTHONPATH'] = str(temp)
        pytest_log = output / 'pytest.log'
        report = output / 'pytest.xml'
        targets = MORL_TESTS if args.morl_only else ('tests',)
        with pytest_log.open('w', encoding='utf-8') as log:
            completed = subprocess.run([sys.executable, '-m', 'pytest', *targets, '-q', '--import-mode=importlib',
                                        f'--junitxml={report}'], cwd=temp, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            # Keep the complete artifact, and make the actual failure visible
            # in the job log rather than reporting only CalledProcessError.
            print(pytest_log.read_text(encoding='utf-8')[-30000:], flush=True)
            completed.check_returncode()
        if args.morl_only:
            require_morl_results(report)
            print(f'PASS {len(MORL_TESTS)} installed-wheel MORL tests from {origin}', flush=True)
            return
        print('PASS pytest', flush=True)
        device = 'cuda' if args.require_cuda else 'cpu'
        run('recording-modes', 'examples/recording_modes.py', '--device', device,
            '--output', output / 'recording-modes.npz')
        run('custom-extension', 'examples/custom_problem_and_method.py', '--device', device,
            '--output', output / 'custom-extension.npz')
        run('custom-extension-replay', 'examples/custom_problem_and_method.py', '--verify', output / 'custom-extension.npz')
        run('synthetic', 'examples/synthetic_workflow.py', '--device', device, '--epochs', '3', '--output', output / 'synthetic.npz')
        run('synthetic-replay', 'examples/synthetic_workflow.py', '--verify', output / 'synthetic.npz')
        for method in ('epo', 'pmgda', 'mgda'):
            result_path = output / f'synthetic-{method}.npz'
            run(f'synthetic-{method}', 'examples/synthetic_workflow.py', '--method', method,
                '--device', device, '--epochs', '3', '--output', result_path)
            run(f'synthetic-{method}-replay', 'examples/synthetic_workflow.py', '--verify', result_path)
        if args.with_mobo:
            for method in ('dirhvego', 'pslmobo', 'psldirhvei'):
                run(method, 'examples/mobo_workflow.py', '--method', method, '--output', output / (method + '.npz'))
        if args.data_root:
            for name in ('adult', 'credit', 'compass'):
                run(name, 'examples/tabular_workflow.py', '--dataset', name, '--data-root', args.data_root.resolve(),
                    '--output-dir', output / name, '--device', device)
                run(name+'-portable-cpu', 'examples/tabular_predict.py', '--bundle', output / name / 'bundle',
                    '--input', output / name / 'test-inputs.csv', '--prefs', output / name / 'prefs.json',
                    '--device', 'cpu', '--output', output / name / 'portable-cpu.npz')
                import numpy as np
                from libmoon.metrics.prediction import assert_logits_close
                with np.load(output / name / 'test-predictions.npz', allow_pickle=False) as expected, \
                        np.load(output / name / 'portable-cpu.npz', allow_pickle=False) as actual:
                    comparison = assert_logits_close(actual['logits'], expected['logits'])
                    np.testing.assert_array_equal(actual['row_positions'], np.arange(len(expected['row_indices'])))
                    replay = dict(device='cpu', rows=len(expected['row_indices']),
                        max_abs_logit_error=float(np.abs(actual['logits']-expected['logits']).max()),
                        rtol=comparison['rtol'], atol=comparison['atol'], policy=comparison['policy'], comparison=comparison, status='passed')
                (output / name / 'portable-replay.json').write_text(json.dumps(replay, indent=2), encoding='utf-8')
        print(f'Installed package: {origin}\nEvidence: {output}')


if __name__ == '__main__':
    main()
