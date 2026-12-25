import os
from pathlib import Path
import random
import shutil
import tempfile
from types import SimpleNamespace

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
_mpl_cache = tempfile.TemporaryDirectory(prefix="libmoon-matplotlib-")
os.environ.setdefault("MPLCONFIGDIR", _mpl_cache.name)

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits


@pytest.fixture
def retained_evidence_space(monkeypatch):
    """Set reported free space only for the requested test output directory."""
    real_disk_usage = shutil.disk_usage

    def set_free(output, free_bytes=5_000_000_000):
        output = output.resolve()

        def disk_usage(path):
            if isinstance(path, (str, os.PathLike)) and Path(path).resolve() == output:
                return SimpleNamespace(free=free_bytes)
            return real_disk_usage(path)

        monkeypatch.setattr(shutil, "disk_usage", disk_usage)

    return set_free


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_default_dtype(torch.float32)
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    # NumPy and SciPy can load separate OpenBLAS pools. Torch's thread setter
    # and MKL_NUM_THREADS do not control those libraries.
    with threadpool_limits(limits=1, user_api='blas'):
        yield
    torch.set_default_dtype(torch.float32)
    from matplotlib import pyplot as plt

    plt.close("all")
