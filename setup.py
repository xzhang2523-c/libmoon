from pathlib import Path
from runpy import run_path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py

this_directory = Path(__file__).parent

# GitHub renders repository-relative links in README.md. The package index
# needs absolute links so that readers can reach the same code and reports.
repository = "https://github.com/xzhang2523-c/libmoon"
manual = "https://libmoondocs.readthedocs.io/en/latest/"
long_description = f"""# LibMOON+ · Multi-objective optimization in PyTorch

Use the Python package `libmoon` to find Pareto trade-offs on CPU or train a
model for many preferences. Start with the [ZDT1 example]({manual}start/Quick_start.html)
or browse the [LibMOON+ repository]({repository}) for runnable scripts and results.

* [Pareto set learning]({manual}guide/psl.html) maps new preferences to designs with one trained model.
* [Multi-objective Bayesian optimization]({manual}guide/mobo.html) selects experiments under a fixed budget.
* [Multi-objective reinforcement learning]({manual}guide/morl.html) compares policies using vector returns.
* [Multi-task learning]({manual}guide/learning.html) balances losses on shared network parameters.

The [installation guide]({manual}start/Installation.html) pairs the examples
with their matching wheel. See the [benchmarks]({repository}/tree/main/results)
for evaluation budgets and reproduction commands.
"""


# These historical modules remain in the development checkout and archived
# experiments, but are outside the supported distribution's solver families.
_NON_DISTRIBUTED_MODULES = {
    ('libmoon.solver', 'bilevel'),
    ('libmoon.solver', 'fosmo'),
    ('libmoon.solver', 'fosmo_storm'),
    ('libmoon.solver', 'forum'),
    ('libmoon.model', 'forum_training'),
    ('libmoon.problem.synthetic', 'bilevel_quadratic'),
    ('libmoon.problem.synthetic', 'fosmo_linear'),
    ('libmoon.problem.synthetic', 'fosmo_stochastic'),
}


class ScopedBuildPy(build_py):
    """Keep the wheel's public scope consistent even with a stale build tree."""

    def find_package_modules(self, package, package_dir):
        return [item for item in super().find_package_modules(package, package_dir)
                if (item[0], item[1]) not in _NON_DISTRIBUTED_MODULES]

    def run(self):
        excluded_outputs = []
        for package, module in sorted(_NON_DISTRIBUTED_MODULES):
            package_parts = package.split('.')
            output = Path(self.get_module_outfile(self.build_lib, package_parts, module))
            source = this_directory.joinpath(*package_parts, f'{module}.py')
            if output.resolve() == source.resolve():
                raise ValueError('Build output must be separate from the package sources.')
            excluded_outputs.append(output)
        super().run()
        # Files from earlier builds can still be picked up by bdist_wheel.
        if not self.dry_run:
            for output in excluded_outputs:
                output.unlink(missing_ok=True)


_SOLVERS = ['cvxopt>=1.3.2,<2', 'cvxpy>=1.4.2,<1.6', 'ecos>=2.0.14,<3']


setup(
    name='libmoon',
    version=run_path(str(this_directory / "libmoon" / "_version.py"))["__version__"],
    author='Xiaoyuan Zhang et al.',
    author_email='xzhang2523-c@my.cityu.edu.hk',
    description='LibMOON+ for multi-objective optimization and Pareto set learning in PyTorch',
    url=repository,
    project_urls={
        'Documentation': manual,
        'Source': repository,
        'Examples': repository + '/tree/main/examples',
        'Benchmarks': repository + '/tree/main/results',
    },
    keywords=[
        'multi-objective optimization', 'Pareto set learning', 'PyTorch',
        'multi-objective Bayesian optimization', 'multi-objective reinforcement learning',
        'multi-task learning',
    ],
    packages=find_packages(include=['libmoon', 'libmoon.*']),
    cmdclass={'build_py': ScopedBuildPy},
    package_data={'libmoon': ['config/*.json',
                             'third_party/*.txt', 'third_party/*.json', 'third_party/*.md',
                             'third_party/reproblems/*.txt',
                             'problem/scuc/data/*.csv', 'problem/scuc/data/*.md',
                             'problem/morl/assets/pgmorl/*.xml', 'problem/morl/assets/pgmorl/*.json']},
    # Users supply tabular datasets separately; do not redistribute person-level
    # records through the wheel even if a local source tree contains them.
    exclude_package_data={'libmoon': ['problem/mtl/mtl_data/*/*.csv']},
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.11',
    install_requires=[
        'numpy>=1.26.2,<2',
        'torch>=2.2.1,<2.7',
        'matplotlib>=3.8.3,<4',
        'tqdm>=4.66.2,<5',
        'pymoo>=0.6.1.1,<0.7',
        'scikit-learn>=1.3,<1.7',
        'scipy>=1.11,<1.15',
        'pandas>=2.1,<3',
    ],
    extras_require={
        'scuc': ['PYPOWER==5.1.21'],
        'solvers': _SOLVERS,
        'plots': ['seaborn>=0.13,<0.14'],
        'dev': [*_SOLVERS, 'seaborn>=0.13,<0.14', 'PYPOWER==5.1.21', 'pytest>=7,<9', 'pytest-cov>=6,<7', 'pytest-timeout>=2,<3',
                'build>=1,<2', 'ruff', 'PyYAML>=6,<7',
                # Figure and table export tests in tests/test_vlmop2_psl.py.
                'reportlab==4.4.9', 'pypdfium2==5.14.0', 'Pillow==12.3.0'],
        'mobo': ['botorch>=0.10,<0.12'],
        'mobo-modern': ['botorch>=0.11.3,<0.12'],
        'value-only-ea': ['pymoo>=0.6.2,<0.7', 'packaging>=23', 'numba>=0.61'],
        'images': ['opencv-python-headless>=4.7,<4.11', 'torchvision>=0.17,<0.22'],
        'morl': ['gymnasium[mujoco]==1.2.3', 'mujoco==3.3.7'],
        'morl-baselines': ['gymnasium[mujoco]==1.2.3', 'mujoco==3.3.7',
                           'mo-gymnasium==1.3.0', 'morl-baselines==1.3.0'],
        'morl-gpils': ['gymnasium[mujoco]==1.2.3', 'mujoco==3.3.7',
                       'mo-gymnasium==1.3.0', 'morl-baselines==1.3.0', 'pycddlib==2.1.6'],
    },
    long_description=long_description,
    long_description_content_type='text/markdown'
)
