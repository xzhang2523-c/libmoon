"""Execute the README Python example using a base-only installed environment.

Run this script with the clean environment's Python after installing the wheel.
Only standard-library modules are imported by the harness itself.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    readme = (root / 'README.md').read_text(encoding='utf-8')
    blocks = re.findall(r'^```python\s*\n(.*?)^```', readme, re.M | re.S)
    if len(blocks) != 1:
        raise RuntimeError('Expected one README Python example; update the harness explicitly')
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.update(PYTHONUTF8='1', MPLBACKEND='Agg', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    receipt = {'readme_sha256': hashlib.sha256(readme.encode()).hexdigest(), 'commands': []}
    with tempfile.TemporaryDirectory(prefix='libmoon-minimal-') as directory:
        work = Path(directory)

        def run(label, *arguments):
            with (output / (label + '.log')).open('w', encoding='utf-8') as log:
                result = subprocess.run([sys.executable, '-I', *map(str, arguments)],
                                        cwd=work, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=120)
            receipt['commands'].append({'name': label, 'exit_code': result.returncode})
            (output / 'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
            if result.returncode:
                raise RuntimeError(f'{label} failed; see {output / (label + ".log")}')
            print(f'PASS {label}', flush=True)

        probe = f'''
import importlib.util, json
from pathlib import Path
import libmoon, torch
from importlib.metadata import version
assert libmoon.__version__ == version("libmoon")
origin = Path(libmoon.__file__).resolve()
assert not origin.is_relative_to(Path({str(root / 'libmoon')!r})), origin
assert 'site-packages' in origin.parts, origin
optional = ['pytest', 'botorch', 'gpytorch', 'torchvision', 'cv2', 'build', 'ruff', 'cvxpy', 'cvxopt', 'ecos', 'seaborn']
present = [name for name in optional if importlib.util.find_spec(name) is not None]
assert not present, f'Environment is not base-only: {{present}}'
simple = libmoon.minimize(libmoon.problem("VLMOP2", n_var=3), steps=2, n_solutions=3)
assert simple["n_iter"] == 2
w = torch.ones(2, requires_grad=True)
libmoon.backward(w.square(), parameters=[w])
torch.testing.assert_close(w.grad, torch.ones_like(w))
try:
    libmoon.minimize(libmoon.problem("ZDT1"), method="EPO", steps=1, n_solutions=2)
except ImportError as exc:
    assert "libmoon[solvers]" in str(exc)
else:
    raise AssertionError("Missing optimization extra should be actionable")
print(json.dumps(dict(origin=str(origin), torch=torch.__version__, optional_absent=optional)))
'''
        run('environment', '-c', probe)
        run('pip-check', '-m', 'pip', 'check')
        example = work / 'readme_example.py'
        example.write_text(blocks[0] + '''
import numpy as np
x = np.asarray(result['x'])
y = np.asarray(result['y'])
assert x.shape == (3, 5) and y.shape == (3, 2)
assert np.isfinite(x).all() and np.isfinite(y).all()
assert (x >= 0).all() and (x <= 1).all()
np.testing.assert_allclose(y, problem.evaluate(x), rtol=1e-6, atol=1e-8)
''', encoding='utf-8')
        run('readme-example', example)
        workflow = work / 'synthetic_workflow.py'
        shutil.copy2(root / 'examples/synthetic_workflow.py', workflow)
        run('save', workflow, '--method', 'tche', '--device', 'cpu', '--epochs', '30',
            '--output', output / 'result.npz')
        run('reload', workflow, '--verify', output / 'result.npz')
        receipt['environment'] = json.loads((output / 'environment.log').read_text(encoding='utf-8'))
        receipt['status'] = 'passed'
        (output / 'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
