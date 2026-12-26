"""Multi-objective evolutionary algorithms with a shared evaluation budget."""

from .backend import MOEA_METHODS
from .solver import solve_moea

__all__ = ["MOEA_METHODS", "solve_moea"]
