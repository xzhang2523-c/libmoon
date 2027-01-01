"""Public API. Keep import and version discovery independent of numerical extras."""
from importlib import import_module
from ._version import __version__ as __version__


_API = ("minimize", "register_method", "GradientMethod", "Problem", "Preference",
        "Termination", "Result", "Recorder")
__all__ = ["__version__", "problem", "backward", "Benchmark", "Optimizer", *_API]


def __getattr__(name):
    if name in _API:
        return getattr(import_module("._api", __name__), name)
    if name == "problem":
        return import_module(".problem", __name__)
    if name == "backward":
        return import_module("._training", __name__).backward
    if name == "Benchmark":
        return import_module(".benchmark", __name__)
    if name == "Optimizer":
        return import_module("torch.optim").Optimizer
    raise AttributeError(name)
