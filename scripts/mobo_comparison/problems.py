"""Freeze the RE21 objective convention used for the two published comparisons."""

import numpy as np
import torch

from libmoon.problem.synthetic.mop import BaseMOP
from libmoon.util.problems import get_problem


class _RecordedRE21(BaseMOP):
    problem_name = "RE21"

    def __init__(self):
        self.raw = get_problem("RE21", normalize=False)
        super().__init__(4, 2, self.raw.lbound, self.raw.ubound)

    def evaluate(self, x):
        values = self.raw.evaluate(x)
        ideal = np.array([1237.8414230005742, 0.002761423749158419])
        span = np.array([2886.3695604236013, 0.039999999999998245]) - ideal
        if torch.is_tensor(values):
            # Original Torch constants were constructed in the default dtype.
            ideal = torch.Tensor(ideal).to(values.device)
            span = torch.Tensor(span).to(values.device)
        scaled = (values - ideal) / span
        scaled[:, 0] *= 0.5
        return scaled


def comparison_problem(name, n_var):
    if name == "RE21":
        return _RecordedRE21()
    return get_problem(name, n_var=n_var)
