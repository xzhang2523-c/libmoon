"""Pareto set learning solvers."""
from .domoo import DOMOO

from .svh import svh_loss

__all__ = ["DOMOO", "svh_loss"]


def __getattr__(name):
    if name == "SVHPSLSolver":
        # Only Algorithm 1 needs the optional MOBO dependencies.
        from .svh_psl import SVHPSLSolver
        return SVHPSLSolver
    raise AttributeError(name)
