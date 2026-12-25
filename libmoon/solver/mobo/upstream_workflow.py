"""Batch-boundary recovery for inherited PSL-MOBO workflows.

The default design is LHS(11D-1), with the inherited 1000/10/1000 PSL
settings. GP and conditional model are refit at each batch, as in the source.
The public bridge accepts two or three objectives; auxiliary reference vectors
have the same dimension as the problem. Recovery requires its recorded source
and runtime, so retain the executed source with historical checkpoints.
"""
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from botorch.utils.transforms import normalize, unnormalize

from libmoon.metrics import compute_hv
from .bounded_workflow import (BudgetedOracle, _rng_state, _set_rng, _local_randomness,
                               _atomic_json, _digest, _runtime, _contract, _validate_success_journal)
from .methods.psldirhvei_solver import PSLDirHVEISolver
from .methods.pslmobo_solver import PSLMOBOSolver
from .methods.numerics import normalize_objectives
from .surrogate_models import GaussianProcess
from .surrogate_models import line_search_recovery
from .utils.lhs import lhs


def _identity(gp_policy=None):
    root = Path(__file__).parent
    files = [Path(__file__), root/'methods/base_solver_pslmobo.py',
             root/'methods/psldirhvei_solver.py', root/'methods/pslmobo_solver.py',
             root/'methods/base_psl_model.py']
    if gp_policy is not None:
        files.append(Path(line_search_recovery.__file__))
    from .surrogate_models.precise_gp import POLICY as PRECISE_POLICY
    base_policy = gp_policy if gp_policy == PRECISE_POLICY else None
    return dict(base=_runtime(base_policy), source={p.relative_to(root).as_posix():
                hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def run_upstream(callback, *, identity, bounds, n_obj, output, seed=0, budget=200,
                 batch=5, reference=(1., 1.), stop_after=None, checkpoint=None,
                 initial=None, initial_design=None, method='psldirhvei', solver_options=None,
                 initial_observations=None, initial_source=None, gp_recovery_policy=None):
    """Run or explicitly continue into a new output directory.

    A failed or outstanding oracle attempt is never silently retried. Recovery
    keeps the original total budget, complete observations and all CPU RNGs.
    A caller-supplied ``initial_design`` uses unit-cube coordinates; by default
    PSL-DirHV-EI retains the historical LHS(11D-1) design and options.
    """
    bounds = np.asarray(bounds, dtype=np.float64)
    if bounds.ndim != 2 or bounds.shape[0] != 2:
        raise ValueError('Finite strictly ordered 2 x D bounds required')
    if initial is None:
        design_array = None if initial_design is None else np.asarray(initial_design)
        if design_array is not None and design_array.ndim != 2:
            raise ValueError('Initial unit design must be a matrix')
        initial = 11*bounds.shape[1]-1 if design_array is None else len(design_array)
    if method not in ('psldirhvei', 'pslmobo'):
        raise ValueError('Unknown inherited PSL-MOBO method')
    common = _contract(identity, bounds, n_obj, reference, 'sobol', seed, budget,
                       initial, batch, initial_design=initial_design,
                       initial_observations=initial_observations, initial_source=initial_source)
    options = dict(n_steps=1000, n_pref_update=10, n_candidate=1000)
    if solver_options is not None:
        if not isinstance(solver_options, dict) or set(solver_options) - set(options):
            raise ValueError('Unknown inherited PSL-MOBO options')
        options.update(solver_options)
    if (any(type(v) is not int or v < 1 for v in options.values())
            or options['n_pref_update'] < n_obj or options['n_candidate'] < batch):
        raise ValueError('Invalid inherited PSL-MOBO options')
    config = dict(identity=identity, bounds=bounds.tolist(), n_obj=n_obj,
                  seed=seed, budget=budget, batch=batch, initial=initial,
                  reference=list(reference), method=method, options=options)
    if gp_recovery_policy is not None:
        config['gp_recovery_policy'] = gp_recovery_policy
    gp_policy = _gp_policy(config)
    if gp_policy is not None:
        config['gp_recovery_policy'] = gp_policy
    runtime = _identity(gp_policy)
    if 'initial_unit_design' in common:
        config['initial_unit_design'] = common['initial_unit_design']
    if 'initial_observations' in common:
        config['initial_observations'] = common['initial_observations']
        config['initial_source'] = common['initial_source']
    if n_obj not in (2, 3) or initial > budget or batch < 1:
        raise ValueError('This source bridge requires two or three objectives and a sufficient budget')
    state = None
    raw = None
    if checkpoint is not None:
        cp = Path(checkpoint)
        envelope = json.loads(cp.read_text(encoding='utf8'))
        state = envelope['state']
        if envelope['schema'] != 'libmoon.upstream_mobo.v1' or envelope['sha256'] != _digest(state):
            raise ValueError('Invalid upstream MOBO checkpoint')
        if state['config'] != config or state['runtime'] != runtime:
            raise ValueError('Upstream MOBO contract/runtime changed')
        raw = (cp.parent/'queries.jsonl').read_bytes()
        if hashlib.sha256(raw).hexdigest() != state['journal_sha256']:
            raise ValueError('Outstanding or changed query journal; explicit investigation required')
        _validate_success_journal(raw, state)
    completed = 0 if state is None else state['completed']
    target = budget if stop_after is None else stop_after
    boundaries = [0, initial, budget]+list(range(initial+batch, budget, batch))
    if type(target) is not int or target not in boundaries or target < completed:
        raise ValueError('Stop only at a committed query-batch boundary')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with _local_randomness():
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        oracle = BudgetedOracle(callback, identity=identity, bounds=bounds, n_obj=n_obj,
                                budget=budget, journal=output/'queries.jsonl')
        design = (torch.from_numpy(lhs(bounds.shape[1], initial)).double()
                  if 'initial_unit_design' not in config else
                  torch.tensor(config['initial_unit_design'], dtype=torch.float64))
        solver_class = PSLDirHVEISolver if method == 'psldirhvei' else PSLMOBOSolver
        solver = solver_class(oracle, design, budget, batch,
                              ref_point=reference, **config['options'])
        solver.x = solver.y = None
        gp_fits = [] if state is None else list(state.get('gp_fits', []))
        before = 0.
        fit_seconds = psl_seconds = acquisition_seconds = 0.
        if state is not None:
            (output/'queries.jsonl').write_bytes(raw)
            oracle.attempted = oracle.succeeded = completed
            oracle.reused_initial = state.get('reused_initial', 0)
            oracle.seen = {np.asarray(row, dtype=np.float64).tobytes() for row in state['x']}
            oracle.duplicates = completed-len(oracle.seen)
            oracle.seconds = state['oracle_seconds']
            if completed:
                solver._record(torch.tensor(state['x'], dtype=torch.float64),
                               torch.tensor(state['y'], dtype=torch.float64))
            before = state['elapsed_seconds']
            timing = state.get('timing', {})
            fit_seconds = timing.get('fit_seconds', 0.)
            psl_seconds = timing.get('psl_seconds', 0.)
            acquisition_seconds = timing.get('acquisition_seconds', 0.)
            if design.tolist() != state['initial_unit_design']:
                raise ValueError('Initial LHS design differs')
            _set_rng(state['rng'])
        started = time.perf_counter()
        def save():
            x = [] if solver.x is None else solver.x.tolist()
            y = [] if solver.y is None else solver.y.tolist()
            metrics = {} if not y else {str(r):float(compute_hv(np.array(y), identity,
                                   ref_point=[r]*n_obj)) for r in (1., 1.2)}
            if y:
                metrics['requested'] = float(compute_hv(np.array(y), identity, ref_point=reference))
            current = dict(config=config, runtime=runtime, completed=oracle.succeeded,
                attempted=oracle.attempted, failed=oracle.failed, exact_duplicate_inputs=oracle.duplicates,
                reused_initial=oracle.reused_initial,
                x=x, y=y, initial_unit_design=design.tolist(), rng=_rng_state(),
                elapsed_seconds=before+time.perf_counter()-started, oracle_seconds=oracle.seconds,
                timing=dict(fit_seconds=fit_seconds, psl_seconds=psl_seconds,
                            acquisition_seconds=acquisition_seconds),
                journal_sha256=hashlib.sha256(oracle.journal.read_bytes()).hexdigest(), hv=metrics)
            if gp_policy is not None:
                current['gp_fits'] = gp_fits
            if state is not None and 'execution_transition' in state:
                current['execution_transition'] = state['execution_transition']
            _atomic_json(output/'checkpoint.json', dict(schema='libmoon.upstream_mobo.v1',
                         state=current, sha256=_digest(current)))
            _atomic_json(output/'result.json', dict(completed=oracle.succeeded,
                attempted=oracle.attempted, failed=oracle.failed, budget=budget,
                reused_initial=oracle.reused_initial, new_attempted=oracle.attempted-oracle.reused_initial,
                exact_duplicate_inputs=oracle.duplicates,
                elapsed_seconds=current['elapsed_seconds'], hv=metrics,
                primary_reference=list(reference), timing=current['timing'],
                status='complete' if oracle.succeeded == budget else 'paused',
                original_options=config['options'], official_test_used=False))
            return current
        current = save()
        while oracle.succeeded < target:
            fit_boundary = oracle.succeeded
            if oracle.succeeded == 0:
                new_x = unnormalize(design, solver.bounds)
            else:
                train_x = normalize(solver.x, solver.bounds)
                train_y = normalize_objectives(solver.y)
                solver.z = -.1*solver.y.new_ones((1, n_obj))
                solver.train_y_nds = train_y[solver.idx_nds[0]].clone()
                if gp_policy is None:
                    solver.gps = GaussianProcess(oracle.n_var, n_obj)
                elif gp_policy == line_search_recovery.POLICY:
                    solver.gps, fits = line_search_recovery.adult_psldirhvei_gp(oracle.n_var, n_obj)
                else:
                    from .surrogate_models.precise_gp import projected_matern52_gp
                    solver.gps, fits = projected_matern52_gp(oracle.n_var, n_obj)
                tick = time.perf_counter()
                solver.gps.fit(train_x.numpy(), train_y.numpy())
                fit_seconds += time.perf_counter()-tick
                tick = time.perf_counter()
                solver._train_psl()
                psl_seconds += time.perf_counter()-tick
                tick = time.perf_counter()
                unit = solver._batch_selection(min(batch, budget-oracle.succeeded))
                acquisition_seconds += time.perf_counter()-tick
                new_x = unnormalize(unit, solver.bounds)
            if oracle.succeeded == 0 and 'initial_observations' in config:
                new_y = oracle.import_initial(new_x, config['initial_observations'], config['initial_source'])
            else:
                new_y = oracle.evaluate(new_x)
            solver._record(new_x, new_y)
            if gp_policy is not None and fit_boundary:
                gp_fits.append(dict(boundary=fit_boundary, objectives=fits))
            current = save()
        return current


def _gp_policy(config):
    from .surrogate_models.precise_gp import POLICY as PRECISE_POLICY
    requested = config.get('gp_recovery_policy')
    if requested == PRECISE_POLICY:
        return requested
    if requested is not None and not (requested == line_search_recovery.POLICY
                                     and config['method'] == 'psldirhvei'
                                     and config['identity'] == line_search_recovery.ADULT_ORACLE):
        raise ValueError('Unsupported GP recovery policy for this method or oracle')
    if config['method'] == 'psldirhvei' and config['identity'] == line_search_recovery.ADULT_ORACLE:
        return line_search_recovery.POLICY
    return None


def bridge_upstream_checkpoint(checkpoint, *, output, expected_source_runtime,
                               expected_source_digest, enable_adult_gp_recovery=False):
    """Bind an independently validated completed-batch prefix to this runtime.

    This operation makes no oracle calls and does not claim cross-runtime
    bitwise equivalence of future model fitting or candidate selection.
    Enabling Adult GP recovery on a legacy prefix requires explicit opt-in.
    """
    checkpoint = Path(checkpoint)
    envelope = json.loads(checkpoint.read_text(encoding='utf8'))
    state = envelope['state']
    if (envelope.get('schema') != 'libmoon.upstream_mobo.v1'
            or envelope.get('sha256') != _digest(state)
            or envelope['sha256'] != expected_source_digest
            or state['runtime'] != expected_source_runtime):
        raise ValueError('Bridge source identity differs from native-reader receipt')
    if state['config']['method'] not in ('psldirhvei', 'pslmobo'):
        raise ValueError('Only inherited PSL-MOBO checkpoints can be bridged')
    journal = (checkpoint.parent/'queries.jsonl').read_bytes()
    if hashlib.sha256(journal).hexdigest() != state['journal_sha256']:
        raise ValueError('Bridge source journal changed or has unresolved attempts')
    _validate_success_journal(journal, state)
    copied = json.loads(json.dumps(state))
    gp_policy = _gp_policy(copied['config'])
    source_policy = copied['config'].get('gp_recovery_policy')
    if source_policy != gp_policy:
        if not (enable_adult_gp_recovery and source_policy is None and gp_policy is not None):
            raise ValueError('Adult GP recovery requires explicit checkpoint transition')
        copied['config']['gp_recovery_policy'] = gp_policy
    with _local_randomness():
        _set_rng(state['rng'])
        copied.update(runtime=_identity(gp_policy), rng=_rng_state(),
                      parent_checkpoint_sha256=envelope['sha256'])
    transition = dict(source_checkpoint=str(checkpoint.resolve()), source_digest=envelope['sha256'],
        source_runtime=state['runtime'], target_runtime=copied['runtime'],
        retained_observations=state['completed'], source_elapsed_seconds=state['elapsed_seconds'],
        new_oracle_queries=0, future_cross_runtime_trajectory_equivalence=False)
    if source_policy != gp_policy:
        transition['gp_recovery_policy'] = gp_policy
    copied['execution_transition'] = transition
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'queries.jsonl').write_bytes(journal)
    _atomic_json(output/'checkpoint.json', dict(schema='libmoon.upstream_mobo.v1',
                                                state=copied, sha256=_digest(copied)))
    _atomic_json(output/'EXECUTION_TRANSITION.json', transition)
    return transition
