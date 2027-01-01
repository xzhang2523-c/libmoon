"""Make the LP/QP extra optional for first-order and analytic methods."""


class _MissingSolver:
    def __getattr__(self, name):
        raise ImportError("This algorithm needs the solver extra: pip install 'libmoon[solvers]'")

    def __call__(self, *args, **kwargs):
        raise ImportError("This algorithm needs the solver extra: pip install 'libmoon[solvers]'")


try:
    from cvxopt import matrix, solvers
except ModuleNotFoundError as error:
    if error.name != 'cvxopt':
        raise
    matrix = solvers = _MissingSolver()
else:
    solvers.options['show_progress'] = False

try:
    import cvxpy as cp
except ModuleNotFoundError as error:
    if error.name != 'cvxpy':
        raise
    cp = _MissingSolver()
