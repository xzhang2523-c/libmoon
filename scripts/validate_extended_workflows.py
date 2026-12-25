"""Validate recent user paths against an installed package outside the checkout.

Runs finite CPU engineering checks only; no image data, CUDA or official test.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--with-morl', action='store_true')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(prefix='libmoon-extended-installed-') as directory:
        work = Path(directory)
        names = ['test_fairgrad_core.py', 'test_morl_ppo.py', 'test_bounded_mobo.py']
        (work/'tests').mkdir()
        for name in names: shutil.copyfile(repo/'tests'/name, work/'tests'/name)
        shutil.copyfile(repo/'examples/morl_swimmer_train.py', work/'morl_train.py')
        def run(label, arguments):
            with (output/(label+'.log')).open('x', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-B', *map(str, arguments)], cwd=work,
                    env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        origin = json.loads(subprocess.check_output([sys.executable, '-B', '-c',
            'import json,libmoon;print(json.dumps(dict(origin=libmoon.__file__)))'],
            cwd=work, env=env, text=True))['origin']
        if Path(origin).resolve().is_relative_to(repo/'libmoon'):
            raise RuntimeError('Expected an installed package, found repository import')
        (output/'IMPORT_ORIGIN.json').write_text(json.dumps(dict(origin=origin)), encoding='utf-8')
        run('core-tests', ['-m', 'pytest', 'tests', '-q', '-o', 'timeout=0',
                           '-p', 'no:cacheprovider', f'--junitxml={output / "tests.xml"}'])
        checks = dict(installed_origin=origin, with_morl=args.with_morl, CUDA_updates=0,
                      official_test_used=False, wall_time_limit=None)
        if args.with_morl:
            run('morl-dependencies', ['-c', 'import gymnasium,mujoco;print(gymnasium.__version__,mujoco.__version__)'])
            for label, preference in [('energy', ['.25', '.75']), ('speed', ['.75', '.25'])]:
                run(label, ['morl_train.py', '--updates', '2', '--n-envs', '1', '--rollout-steps', '256',
                            '--preference', *preference, '--output', output/label])
                run(label+'-evaluation', ['morl_train.py', '--evaluate', output/label/'policy.pt',
                                         '--eval-episodes', '1', '--output', output/(label+'-evaluation')])
            run('prefix', ['morl_train.py', '--updates', '1', '--n-envs', '1', '--rollout-steps', '256',
                           '--preference', '.25', '.75', '--output', output/'prefix'])
            run('resume', ['morl_train.py', '--updates', '1', '--resume', output/'prefix/update-0001.pt',
                           '--output', output/'resumed'])
            import torch
            from libmoon.model.cifar100_runner import _same
            a = torch.load(output/'energy/update-0002.pt', map_location='cpu', weights_only=True)
            b = torch.load(output/'resumed/update-0002.pt', map_location='cpu', weights_only=True)
            a.pop('history'); b.pop('history')
            if not _same(a, b): raise AssertionError('Fresh-process continuation differs')
            checks.update(real_MuJoCo=True, preferences=[[.25, .75], [.75, .25]],
                          fresh_process_full_training_state_equal=True,
                          primary_training_transitions=1024, recovery_control_transitions=512,
                          fresh_process_evaluation_transitions=1000,
                          formal_training=False, performance_claim=False)
        (output/'VALIDATION.json').write_text(json.dumps(dict(status='passed', **checks), indent=2), encoding='utf-8')
        print(json.dumps(dict(status='passed', **checks)), flush=True)


if __name__ == '__main__': main()
