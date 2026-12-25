"""SMOG with three source tasks and one target, adapted from Appendix C.3."""

from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from libmoon.solver.mobo.unified_workflow import run_mobo


def sources(x):
    shifts = np.arange(-1, 2) * np.pi / 12
    return np.sin(x[:, :, None] + shifts + np.array([[0.0], [np.pi / 6]]))


def target(x):
    weights = np.array([[0.5, 0.35, 0.15], [0.4, 0.4, 0.2]])
    return (sources(x) * weights).sum(-1)


def main():
    unit = np.linspace(0.0, 1.0, 12)[:, None]
    observed = sources((2 * unit - 1) * np.pi)
    history = [dict(unit_x=unit, y=observed[..., j]) for j in range(3)]
    with TemporaryDirectory() as work:
        summary = run_mobo(
            target,
            method="smog",
            identity="shifted-sine",
            output=Path(work) / "demo",
            bounds=[[-np.pi], [np.pi]],
            n_obj=2,
            reference=[1.2, 1.2],
            seed=7,
            initial_design=[[0.1], [0.6]],
            budget=6,
            batch=1,
            solver_options=dict(
                meta_tasks=history,
                fit_steps=30,
                fit_restarts=1,
                mc_samples=32,
                raw_samples=32,
                num_restarts=3,
                maxiter=30,
            ),
        )
        print("Target evaluations", summary["charged"], "HV", summary["primary_hv"])


if __name__ == "__main__":
    main()
