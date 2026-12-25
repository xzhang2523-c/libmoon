import importlib
from importlib.resources import files
import warnings


def test_gp_import_does_not_replace_global_warning_function():
    original_warn = warnings.warn
    module = importlib.import_module("libmoon.solver.mobo.surrogate_models.gaussian_process")
    importlib.reload(module)
    assert warnings.warn is original_warn


def test_solver_resources_are_installed():
    assert files("libmoon").joinpath("config/pmgda.json").is_file()
    assert files("libmoon.solver.mobo.methods").joinpath("pslmobo_solver.py").is_file()
