"""Multi-objective test problems."""

from .many_objective import ManyObjective

__all__ = ["ManyObjective"]

# Keep libmoon.problem.synthetic and from libmoon import problem working
# regardless of import order. Both refer to the same callable namespace.
import sys
from types import ModuleType


class _Problems(ModuleType):
    def __call__(self, name, **options):
        """Construct a named LibMOON problem using the existing registry."""
        from ..util import get_problem
        return get_problem(name, **options)


sys.modules[__name__].__class__ = _Problems
