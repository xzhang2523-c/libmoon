"""Common initial-design and query-budget entry for MOBO methods.

Each method receives the same caller-supplied unit-cube initial design. Initial,
repeated and failed attempts count against the original vector-query budget.
Saved initial observations can be explicitly imported and charged without a new query.
Checkpoints and their journals remain method-specific and resume explicitly.
"""
import json
from pathlib import Path

import numpy as np

from .bounded_workflow import _contract, resume_bounded, run_bounded

BOUNDED = ('sobol', 'dirhvego', 'mobo_osd', 'stage_bo', 'mocobo', 'jes')
UPSTREAM = ('psldirhvei', 'pslmobo')
BOTORCH = ('qlogehvi', 'qlognparego', 'smog')


def _summary(method, native, *, output):
    if method in BOUNDED + BOTORCH:
        completed = native['completed']
        config = native
        hv = native['hv'].get(str(completed))
        attempted, failed = native['attempted'], native['failed']
        duplicates = native['exact_duplicate_inputs']
        budget = native['budget']
        reference = native['reference']
        timing = {key: native[key] for key in
                  ('elapsed_seconds', 'oracle_seconds', 'fit_seconds', 'acquisition_seconds')}
        timing['psl_seconds'] = 0.
    else:
        completed = native['completed']
        config = native['config']
        hv = native['hv'].get('requested')
        attempted, failed = native['attempted'], native['failed']
        duplicates = native['exact_duplicate_inputs']
        budget = config['budget']
        reference = config['reference']
        timing = dict(native['timing'], elapsed_seconds=native['elapsed_seconds'],
                      oracle_seconds=native['oracle_seconds'])
    result = dict(method=method, completed=completed, attempted=attempted, failed=failed,
                  duplicate_inputs=duplicates, budget=budget, remaining=budget-attempted,
                  charged=attempted, reused_initial=native.get('reused_initial', 0),
                  new_attempted=attempted-native.get('reused_initial', 0),
                  primary_reference=reference, primary_hv=hv,
                  initial_queries_in_budget=config['initial'], timing=timing,
                  output=str(Path(output)), checkpoint=str(Path(output)/'checkpoint.json'))
    if 'cover' in native:
        result['cover'] = native['cover']
    if 'gp_recovery_policy' in config:
        result['gp_recovery_policy'] = config['gp_recovery_policy']
    return result


def run_mobo(callback, *, method, identity, bounds, n_obj, reference, output,
             seed, budget, batch, initial_design, stop_after=None, solver_options=None,
             initial_observations=None, initial_source=None, gp_recovery_policy=None):
    """Start one method using a shared unit-cube design and total query budget.

    The caller can use the same design for all supported methods. Each independent
    run still charges its initial rows to its own total budget. For Sobol, a
    supplied initial design is followed by a newly seeded Sobol stream; the
    externally supplied rows are not silently counted as Sobol-generated rows.
    Explicit GP recovery is supported for the inherited GP-based methods and remains bound on resume;
    individual policies can impose narrower problem contracts.
    'jes' uses BoTorch joint entropy search on sampled Pareto sets and
    fronts. The reference point only affects reported hypervolume.
    For 'mobo_osd', solver_options can set n_beta, delta, n_points,
    n_cells, cell_capacity, maxiter and fit_maxiter. The callback receives physical
    designs in batches, including a shorter last batch when needed.
    'stage_bo' uses adaptive epsilon constraints. For batch > 1, pending
    queries are conditioned on GP means. 'mocobo' uses coverage improvement
    with solver_options={"k": 1} by default. Choose k < n_obj and k <= batch.
    For 'smog', pass solver_options={"meta_tasks": [{"unit_x": X, "y": Y}, ...]}.
    Source tasks use the same coordinates and objective order as the target.
    Their historical observations are saved in the checkpoint and cost no target queries.
    """
    if method not in BOUNDED + UPSTREAM + BOTORCH:
        raise ValueError('Unknown unified MOBO method')
    if gp_recovery_policy is not None and method not in ('dirhvego', *UPSTREAM):
        raise ValueError('GP recovery is supported only for GP-based inherited methods')
    design = np.asarray(initial_design, dtype=np.float64)
    if design.ndim != 2:
        raise ValueError('Initial unit design must be a matrix')
    initial = len(design)
    _contract(identity, bounds, n_obj, reference, 'sobol', seed, budget, initial,
              batch, initial_design=design, initial_observations=initial_observations,
              initial_source=initial_source)
    common = dict(identity=identity, bounds=bounds, n_obj=n_obj, reference=reference,
                  output=output, seed=seed, budget=budget, initial=initial, batch=batch,
                  initial_design=design, stop_after=stop_after, method=method,
                  initial_observations=initial_observations, initial_source=initial_source)
    if method in BOUNDED:
        native = run_bounded(callback, **common, gp_recovery_policy=gp_recovery_policy,
                             solver_options=solver_options)
    elif method in UPSTREAM:
        from .upstream_workflow import run_upstream
        native = run_upstream(callback, **common, solver_options=solver_options,
                              gp_recovery_policy=gp_recovery_policy)
    else:
        if method in ('qlogehvi', 'smog'):
            from .qlogehvi_workflow import run_qlogehvi as run_backend
        else:
            from .qlognparego_workflow import run_qlognparego as run_backend
        if method != 'smog':
            common.pop('method')
        common.pop('initial')
        native = run_backend(callback, **common, solver_options=solver_options)
    return _summary(method, native, output=output)


def resume_mobo(callback, checkpoint, *, identity, bounds, n_obj, reference,
                output, stop_after=None):
    """Resume the saved method and original budget, without replaying queries."""
    envelope = json.loads(Path(checkpoint).read_text(encoding='utf-8'))
    state = envelope['state']
    config = state['config']
    method = config['method']
    if method in BOUNDED and envelope.get('schema') == 'libmoon.mobo.batch_checkpoint.v1':
        native = resume_bounded(callback, checkpoint, identity=identity, bounds=bounds,
                                n_obj=n_obj, reference=reference, output=output,
                                stop_after=stop_after)
    elif method in UPSTREAM and envelope.get('schema') == 'libmoon.upstream_mobo.v1':
        from .upstream_workflow import run_upstream
        native = run_upstream(callback, identity=identity, bounds=bounds, n_obj=n_obj,
            reference=reference, output=output, seed=config['seed'], budget=config['budget'],
            batch=config['batch'], initial=config['initial'],
            initial_design=config.get('initial_unit_design'), method=method,
            initial_observations=config.get('initial_observations'), initial_source=config.get('initial_source'),
            solver_options=config['options'], stop_after=stop_after, checkpoint=checkpoint,
            gp_recovery_policy=config.get('gp_recovery_policy'))
    elif method in ('qlogehvi', 'smog') and envelope.get('schema') == 'libmoon.qlogehvi.v2':
        from .qlogehvi_workflow import resume_qlogehvi
        native = resume_qlogehvi(callback, checkpoint, identity=identity, bounds=bounds,
                                 n_obj=n_obj, reference=reference, output=output,
                                 stop_after=stop_after)
    elif method == 'qlognparego' and envelope.get('schema') == 'libmoon.qlognparego.v1':
        from .qlognparego_workflow import resume_qlognparego
        native = resume_qlognparego(callback, checkpoint, identity=identity, bounds=bounds,
                                   n_obj=n_obj, reference=reference, output=output,
                                   stop_after=stop_after)
    else:
        raise ValueError('Unsupported method or checkpoint schema')
    return _summary(method, native, output=output)
