"""Reconstruct recorded call counts without using the live CostAudit wrapper."""
from collections import Counter
import numpy as np


FIELDS = dict(objective_batches='objective_batch', jacobian_batches='jacobian_batch',
              autograd_vjp_calls='autograd_vjp', autograd_backward_calls='autograd_backward',
              cvxpy_calls='cvxpy_solve', cvxopt_lp_calls='cvxopt_lp',
              cvxopt_qp_calls='cvxopt_qp', glpk_backend_calls='glpk_lp')
SOLVERS = {'cvxpy_solve', 'cvxopt_lp', 'cvxopt_qp', 'glpk_lp'}


def recount_events(events, require_success=True):
    """Validate parent ordering before traversing ancestors (reject cycles)."""
    kinds = Counter()
    roots = 0
    failed = 0
    for index, event in enumerate(events):
        if type(event.get('id')) is not int or event['id'] != index:
            raise ValueError('Event identifiers must be contiguous in recorded order')
        parent = event.get('parent')
        if parent is not None and (type(parent) is not int or not 0 <= parent < index):
            raise ValueError('Event parent must refer to an earlier event')
        if event.get('kind') not in FIELDS.values():
            raise ValueError('Unrecognized cost event kind')
        if event.get('status') not in {'ok', 'failed'}:
            raise ValueError('Unfinished or invalid event status')
        failed += event['status'] == 'failed'
        kinds[event['kind']] += 1
        if event['kind'] in SOLVERS:
            ancestor = parent
            nested = False
            while ancestor is not None:
                nested |= events[ancestor]['kind'] in SOLVERS
                ancestor = events[ancestor]['parent']
            roots += not nested
    if require_success and failed:
        raise ValueError('Successful run contains failed call events')
    return dict({field: kinds[kind] for field, kind in FIELDS.items()},
                solver_requests=roots, failed_events=failed)


def verify_costs(events, counts, batch_rows, *, expected_points, gradient_points):
    """Check successful-run events and batches plus declared gradient accounting.

    The old array format does not save per-batch requires_grad flags. Thus
    gradient_points is a caller-supplied execution-contract check, not a value
    independently reconstructed from flags in the archived arrays.
    """
    observed = recount_events(events)
    for field, value in observed.items():
        if type(counts.get(field)) is not int or counts[field] != value:
            raise ValueError(f'Cost count mismatch: {field}')
    rows = np.asarray(batch_rows)
    if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or not len(rows) or np.any(rows <= 0):
        raise ValueError('Batch rows must be positive integer counts')
    if len(rows) != observed['objective_batches']:
        raise ValueError('Objective events do not match saved evaluation batches')
    points = int(rows.sum())
    if points != expected_points or counts.get('objective_points') != points:
        raise ValueError('Objective point budget mismatch')
    if not 0 <= gradient_points <= points:
        raise ValueError('Invalid gradient point contract')
    if (counts.get('gradient_enabled_points') != gradient_points
            or counts.get('no_grad_points') != points-gradient_points):
        raise ValueError('Gradient accounting disagrees with the execution contract')
    return dict(observed, objective_points=points)
