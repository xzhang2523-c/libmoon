"""Explicit two-objective adapters for the final synthetic protocol.

This module does not launch optimization or choose hyperparameters. The running
development snapshot deliberately does not depend on it.
"""
import numpy as np

from libmoon.problem.synthetic.dtlz import DTLZ2
from libmoon.util.problems import get_problem
from scripts.synthetic_suite import objectives


SUPPORTED = {'ZDT1', 'ZDT2', 'VLMOP2', 'DTLZ2'}


def validate_task(task):
    if task.get('name') not in SUPPORTED:
        raise ValueError('Unsupported formal problem')
    if type(task.get('n_obj')) is not int or task['n_obj'] != 2:
        raise ValueError('The formal protocol requires exactly two objectives')
    if type(task.get('n_var')) is not int or task['n_var'] < 2:
        raise ValueError('At least two decision variables are required')
    ref = np.asarray(task.get('hv_ref'), dtype=np.float64)
    if ref.shape != (2,) or not np.isfinite(ref).all():
        raise ValueError('A finite two-dimensional HV reference is required')


def make_problem(task):
    """Do not inherit DTLZ's public three-objective constructor default."""
    validate_task(task)
    if task['name'] == 'DTLZ2':
        problem = DTLZ2(n_var=task['n_var'], n_obj=task['n_obj'])
    else:
        problem = get_problem(task['name'], n_var=task['n_var'])
    if (problem.n_var, problem.n_obj) != (task['n_var'], task['n_obj']):
        raise ValueError('Constructed problem does not match protocol dimensions')
    return problem


def independent_objectives(task, x):
    """Float64 audit formula independent of the LibMOON problem evaluation."""
    validate_task(task)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != task['n_var'] or not np.isfinite(x).all():
        raise ValueError('Expected finite decision matrix matching task dimensions')
    if task['name'] != 'DTLZ2':
        return objectives(task['name'], x)
    radius = 1 + np.square(x[:, 1:] - .5).sum(axis=1)
    angle = x[:, 0] * (np.pi / 2)
    return radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
