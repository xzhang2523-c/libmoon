"""Pareto set learning solvers."""
from .domoo import DOMOO
from .mosel import MOSEL
from .neural_es import NeuralES
from .phn_hvvs import phn_hvvs_loss, voronoi_preferences
from .palora import PaLoRA, palora_preferences
from .svh import svh_loss

__all__ = ["DOMOO", "PaLoRA", "palora_preferences", "svh_loss",
           "MOSEL", "NeuralES", "phn_hvvs_loss", "voronoi_preferences"]


def __getattr__(name):
    if name == "SVHPSLSolver":
        # Only Algorithm 1 needs the optional MOBO dependencies.
        from .svh_psl import SVHPSLSolver
        return SVHPSLSolver
    raise AttributeError(name)
