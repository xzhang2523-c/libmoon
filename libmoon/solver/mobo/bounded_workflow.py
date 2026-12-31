"""Bounded CPU Bayesian optimization with a journal of real queries."""
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import time
import uuid

import numpy as np
import torch

from libmoon.metrics import compute_hv


class BudgetedOracle:
    """All calls return full objective vectors; repeats/failures spend budget.

    A callback accepts a batch of physical coordinates as a NumPy float64 array.
    Every attempted row spends budget. Explicitly imported initial observations
    also spend budget, but are recorded separately from new callback queries.
    """
    def __init__(self, callback, *, identity, bounds, n_obj, budget, journal):
        bounds = np.asarray(bounds, dtype=np.float64)
        if bounds.ndim != 2 or bounds.shape[0] != 2 or not np.isfinite(bounds).all() or (bounds[0] >= bounds[1]).any():
            raise ValueError('Finite strictly ordered 2 x D bounds required')
        if type(budget) is not int or budget < 1 or type(n_obj) is not int or n_obj < 2:
            raise ValueError('Positive query budget and at least two objectives required')
        self.callback, self.identity = callback, identity
        self.lbound, self.ubound = bounds
        self.n_var, self.n_obj, self.n_cons = bounds.shape[1], n_obj, 0
        self.problem_name = identity
        self.budget, self.attempted, self.succeeded, self.failed = budget, 0, 0, 0
        self.reused_initial = 0
        self.seconds = 0.; self.seen = set(); self.duplicates = 0
        self.journal = Path(journal)
        with self.journal.open('x', encoding='utf-8') as f:
            f.write(json.dumps(dict(event='contract', identity=identity, bounds=bounds.tolist(),
                                    budget=budget, direction='minimize', objectives=n_obj))+'\n')

    def _record(self, record):
        with self.journal.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())

    def evaluate(self, x):
        if isinstance(x, torch.Tensor) and x.device.type != 'cpu': raise ValueError('CPU workflow only')
        a = np.asarray(x, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != self.n_var or not len(a) or not np.isfinite(a).all():
            raise ValueError('Finite N x D query required')
        if (a < self.lbound).any() or (a > self.ubound).any(): raise ValueError('Out of bounds query')
        if self.attempted + len(a) > self.budget: raise ValueError('Query budget exhausted')
        start_id = self.attempted
        self.attempted += len(a)
        for row in a:
            key = row.tobytes()
            self.duplicates += key in self.seen; self.seen.add(key)
        self._record(dict(event='attempt', start=start_id, count=len(a), x=a.tolist()))
        started = time.perf_counter()
        try:
            y = np.asarray(self.callback(a.copy()), dtype=np.float64)
            if y.shape != (len(a), self.n_obj) or not np.isfinite(y).all():
                raise ValueError('Oracle returned invalid objective vectors')
        except Exception as error:
            elapsed = time.perf_counter()-started; self.seconds += elapsed; self.failed += len(a)
            self._record(dict(event='failure', start=start_id, count=len(a), elapsed_seconds=elapsed,
                              error_type=type(error).__name__, error=str(error)))
            raise
        elapsed = time.perf_counter()-started; self.seconds += elapsed; self.succeeded += len(a)
        self._record(dict(event='success', start=start_id, count=len(a), y=y.tolist(), elapsed_seconds=elapsed))
        return torch.from_numpy(y) if isinstance(x, torch.Tensor) else y

    def import_initial(self, x, observations, source):
        """Charge explicitly identified saved observations without a callback."""
        a = np.asarray(x, dtype=np.float64)
        y = np.asarray(observations, dtype=np.float64)
        if (self.attempted or a.ndim != 2 or a.shape[1] != self.n_var or not len(a)
                or len(a) > self.budget or not np.isfinite(a).all()
                or (a < self.lbound).any() or (a > self.ubound).any()
                or y.shape != (len(a), self.n_obj) or not np.isfinite(y).all()
                or not isinstance(source, str) or not source):
            raise ValueError('Invalid saved initial observations')
        self.attempted = self.succeeded = self.reused_initial = len(a)
        for row in a:
            key = row.tobytes()
            self.duplicates += key in self.seen; self.seen.add(key)
        self._record(dict(event='attempt', start=0, count=len(a), x=a.tolist(),
                          origin='reused', source=source))
        self._record(dict(event='success', start=0, count=len(a), y=y.tolist(),
                          elapsed_seconds=0., origin='reused', source=source))
        return torch.from_numpy(y) if isinstance(x, torch.Tensor) else y


def __getattr__(name):
    # Keep the historical imports while letting value-only solvers use the
    # query journal without installing the optional Bayesian backend.
    if name in {"DirHVEGOSolver", "TimedDirHVEGO"}:
        from .methods import dirhvego_solver
        return getattr(dirhvego_solver, name)
    raise AttributeError(name)


def _initial_unit_design(initial_design, initial, n_var):
    """Validate a caller-supplied design in normalized unit coordinates."""
    if initial_design is None:
        return None
    design = np.asarray(initial_design, dtype=np.float64)
    if (design.shape != (initial, n_var) or not np.isfinite(design).all()
            or (design < 0).any() or (design > 1).any()):
        raise ValueError('Initial unit design must be a finite initial x D array in [0,1]')
    return design.tolist()


_ACQUISITIONS = {'mobo_osd': 'osd', 'stage_bo': 'stage_bo', 'mocobo': 'mocobo', 'jes': 'jes'}


def _acquisition(method):
    from importlib import import_module
    return import_module('.' + _ACQUISITIONS[method], package=__package__)


def _configure(config, values):
    method = config['method']
    if method in _ACQUISITIONS:
        opts = _acquisition(method).options(values, config['n_obj'])
        if method == 'mocobo' and opts['k'] > min(config['initial'], config['batch']):
            raise ValueError('MOCOBO requires k <= initial and k <= batch')
        config['solver_options'] = opts
    elif values is not None:
        raise ValueError('Bounded methods use their recorded fixed solver options')


def _contract(identity, bounds, n_obj, reference, method, seed, budget, initial, batch,
              initial_design=None, initial_observations=None, initial_source=None):
    if method not in ('dirhvego', 'sobol', *_ACQUISITIONS): raise ValueError('Unknown method')
    if any(type(v) is not int or v < 1 for v in (budget, initial, batch)) or initial > budget:
        raise ValueError('Invalid initial/batch/query budget')
    if initial < 2 or type(n_obj) is not int or n_obj < 2:
        raise ValueError('At least two initial points and objectives required')
    if not isinstance(identity, str) or not identity or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Nonempty oracle identity and uint32 seed required')
    bounds = np.asarray(bounds, dtype=np.float64)
    if bounds.ndim != 2 or bounds.shape[0] != 2 or not bounds.shape[1] or not np.isfinite(bounds).all() or (bounds[0] >= bounds[1]).any():
        raise ValueError('Finite strictly ordered 2 x D bounds required')
    reference = np.asarray(reference, dtype=np.float64)
    if reference.shape != (n_obj,) or not np.isfinite(reference).all(): raise ValueError('Invalid reference')
    config = dict(identity=identity, bounds=bounds.tolist(), n_obj=n_obj, reference=reference.tolist(),
                method=method, seed=seed, budget=budget, initial=initial, batch=batch,
                solver_options=dict(n_partitions=8, moead_iterations=3) if method == 'dirhvego' else {})
    design = _initial_unit_design(initial_design, initial, bounds.shape[1])
    if design is not None:
        config['initial_unit_design'] = design
    if initial_observations is None:
        if initial_source is not None: raise ValueError('Initial source requires saved observations')
    else:
        values = np.asarray(initial_observations, dtype=np.float64)
        if (design is None or values.shape != (initial, n_obj) or not np.isfinite(values).all()
                or not isinstance(initial_source, str) or not initial_source.strip()):
            raise ValueError('Saved initial observations require a design, finite initial x M values and source')
        config['initial_observations'] = values.tolist()
        config['initial_source'] = initial_source
    return config


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _runtime(gp_recovery_policy=None):
    # The core refits its GP at every batch; replay requires the same numerical stack.
    names = ('torch', 'numpy', 'scipy', 'scikit-learn', 'botorch', 'pymoo')
    code = Path(__file__).resolve()
    files = [code, code.parent/'methods/base_solver_mobod.py', code.parent/'methods/dirhvego_solver.py',
             code.parent/'methods/numerics.py', code.parent/'utils/lhs.py',
             code.parent/'surrogate_models/gaussian_process.py']
    if gp_recovery_policy is not None:
        files.append(code.parent/'surrogate_models/line_search_recovery.py')
    from .surrogate_models.precise_gp import POLICY as PRECISE_POLICY
    if gp_recovery_policy == PRECISE_POLICY:
        files.append(code.parent/'surrogate_models/precise_gp.py')
    result = dict(python=platform.python_version(), system=platform.system(),
                  packages={name: version(name) for name in names},
                  implementation={str(p.relative_to(code.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    if gp_recovery_policy == PRECISE_POLICY:
        result['gp_longdouble_epsilon'] = str(np.finfo(np.longdouble).eps)
    return result


def _batch_runtime(config):
    if config['method'] not in _ACQUISITIONS:
        return _runtime(config.get('gp_recovery_policy'))
    root = Path(__file__).resolve().parent
    files = ['bounded_workflow.py', _ACQUISITIONS[config['method']] + '.py']
    packages = ['torch', 'numpy', 'scipy', 'pymoo']
    if config['method'] == 'jes':
        packages.extend(['botorch', 'gpytorch', 'linear-operator'])
    else:
        files.append('osd_gp.py')
        if config['method'] != 'mobo_osd':
            files.append('posterior.py')
    return dict(python=platform.python_version(), system=platform.system(),
                packages={k: version(k) for k in packages},
                implementation={f: hashlib.sha256((root/f).read_bytes()).hexdigest()
                                for f in files})


def _bind_gp_recovery_policy(config, policy):
    """Bind an explicit GP recovery to the method and its checkpoint."""
    if policy is None:
        return
    from .surrogate_models.line_search_recovery import ADULT_ORACLE, POLICY
    from .surrogate_models.precise_gp import POLICY as PRECISE_POLICY
    adult_valid = (policy == POLICY and config['identity'] == ADULT_ORACLE and config['n_obj'] == 2
                   and config['bounds'] == [[0., 0., 0.], [1., 1., 1.]])
    if config['method'] != 'dirhvego' or not (adult_valid or policy == PRECISE_POLICY):
        raise ValueError('Unsupported GP recovery policy for this method or oracle')
    config['gp_recovery_policy'] = policy


def _rng_state():
    n = np.random.get_state()
    return dict(torch=torch.get_rng_state().tolist(),
                numpy=[n[0], n[1].tolist(), n[2], n[3], n[4]], python=random.getstate())


def _set_rng(state):
    n = state['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(torch.tensor(state['torch'], dtype=torch.uint8))
    def tuples(value): return tuple(map(tuples, value)) if isinstance(value, (list, tuple)) else value
    random.setstate(tuples(state['python']))


@contextmanager
def _local_randomness():
    previous = _rng_state()
    try: yield
    finally: _set_rng(previous)


def _atomic_json(path, value):
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.flush(); os.fsync(f.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists(): temporary.unlink()


def _boundary_target(config, stop_after, completed):
    target = config['budget'] if stop_after is None else stop_after
    valid = [0, config['initial'], config['budget']]
    valid += list(range(config['initial']+config['batch'], config['budget'], config['batch']))
    if type(target) is not int or target not in valid or target < completed:
        raise ValueError('stop_after must be a completed batch boundary within the original total budget')
    return target


def _validate_success_journal(raw, state):
    """Validate completed actual queries and explicitly reused initial rows."""
    events = [json.loads(line) for line in raw.splitlines()]
    if not events or events[0].get('event') != 'contract':
        raise ValueError('Missing oracle journal contract')
    contract = events.pop(0)
    c = state['config']
    expected_contract = dict(identity=c['identity'], bounds=c['bounds'], budget=c['budget'],
                             objectives=c['n_obj'], direction='minimize')
    if any(contract.get(k) != v for k, v in expected_contract.items()):
        raise ValueError('Journal contract mismatch')
    if len(events) % 2: raise ValueError('Unresolved oracle journal attempt')
    count = reused = 0; x = []; y = []
    for attempt, success in zip(events[::2], events[1::2]):
        n = attempt.get('count')
        if ((attempt.get('event'), success.get('event')) != ('attempt', 'success')
                or attempt.get('start') != count or success.get('start') != count
                or type(n) is not int or n < 1 or n != success.get('count')
                or len(attempt.get('x', [])) != n or len(success.get('y', [])) != n):
            raise ValueError('Failed or discontinuous oracle journal')
        origin = attempt.get('origin', 'queried')
        if success.get('origin', 'queried') != origin:
            raise ValueError('Oracle journal origin mismatch')
        if origin == 'reused':
            if (count != 0 or n != c['initial'] or 'initial_observations' not in c
                    or attempt.get('source') != c.get('initial_source')
                    or success.get('source') != c.get('initial_source')
                    or success['y'] != c['initial_observations']):
                raise ValueError('Reused initial observations do not match journal contract')
            bounds = np.asarray(c['bounds'])
            design = np.asarray(c['initial_unit_design'])
            physical = bounds[0]+(bounds[1]-bounds[0])*design
            if not np.array_equal(np.asarray(attempt['x']), physical):
                raise ValueError('Reused initial design does not match journal contract')
            reused += n
        elif origin != 'queried':
            raise ValueError('Unknown oracle journal origin')
        x += attempt['x']; y += success['y']; count += n
    if (count != state['completed'] or x != state['x'] or y != state['y']
            or reused != state.get('reused_initial', 0)
            or (count and 'initial_observations' in c and reused != c['initial'])):
        raise ValueError('Checkpoint observations do not match completed oracle journal')


def _read_checkpoint(path):
    path = Path(path)
    envelope = json.loads(path.read_text(encoding='utf-8'))
    state = envelope['state']
    if envelope.get('schema') != 'libmoon.mobo.batch_checkpoint.v1' or _digest(state) != envelope.get('sha256'):
        raise ValueError('Unsupported or corrupted MOBO checkpoint')
    if state['runtime'] != _batch_runtime(state['config']):
        raise ValueError('Checkpoint numerical runtime or implementation changed')
    journal = path.parent/'queries.jsonl'
    raw = journal.read_bytes()
    if len(raw) != state['journal']['bytes'] or hashlib.sha256(raw).hexdigest() != state['journal']['sha256']:
        raise ValueError('Journal changed after checkpoint; outstanding/failed queries cannot be replayed')
    _validate_success_journal(raw, state)
    return state, raw, envelope['sha256']


def _execute(callback, config, output, *, stop_after=None, state=None, journal=None, parent=None):
    completed = 0 if state is None else state['completed']
    target = _boundary_target(config, stop_after, completed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(config['seed']); np.random.seed(config['seed']); random.seed(config['seed'])
    oracle = BudgetedOracle(callback, identity=config['identity'], bounds=config['bounds'], n_obj=config['n_obj'],
                            budget=config['budget'], journal=output/'queries.jsonl')
    engine = torch.quasirandom.SobolEngine(oracle.n_var, scramble=True, seed=config['seed'])
    design = (engine.draw(config['initial']).to(torch.float64)
              if 'initial_unit_design' not in config else
              torch.tensor(config['initial_unit_design'], dtype=torch.float64))
    x = np.empty((0, oracle.n_var)); y = np.empty((0, oracle.n_obj)); hv = {}
    elapsed_before = acquisition_before = fit_seconds = 0.
    gp_policy = config.get('gp_recovery_policy')
    gp_fits = [] if state is None else list(state.get('gp_fits', []))
    batch_key = _ACQUISITIONS.get(config['method'], '') + '_batches'
    batches = [] if state is None else list(state.get(batch_key, []))
    solver = None
    if config['method'] == 'dirhvego':
        from pymoo.util.ref_dirs import get_reference_directions
        from .methods.dirhvego_solver import TimedDirHVEGO
        solver = TimedDirHVEGO(oracle, design, config['budget'], config['batch'],
                              ref_point=config['reference'], **config['solver_options'])
        solver.ref_vecs = torch.from_numpy(get_reference_directions('uniform', oracle.n_obj, n_partitions=8))
        if config['batch'] > len(solver.ref_vecs): raise ValueError('Batch exceeds available acquisition candidates')
        solver.acquisition_seconds = 0.
    if state is not None:
        (output/'queries.jsonl').write_bytes(journal)
        x = np.array(state['x'], dtype=np.float64).reshape(-1, oracle.n_var)
        y = np.array(state['y'], dtype=np.float64).reshape(-1, oracle.n_obj)
        oracle.attempted = oracle.succeeded = completed
        oracle.reused_initial = state.get('reused_initial', 0)
        oracle.seen = {row.tobytes() for row in x}
        oracle.duplicates = completed-len(oracle.seen)
        oracle.seconds = state['timing']['oracle_seconds']
        hv = state['hv'].copy()
        elapsed_before = state['timing']['elapsed_seconds']
        acquisition_before = state['timing']['acquisition_seconds']
        fit_seconds = state['timing']['fit_seconds']
        if engine.num_generated < state['sobol_generated']:
            engine.fast_forward(state['sobol_generated']-engine.num_generated)
        if solver is not None and completed: solver._record(torch.from_numpy(x), torch.from_numpy(y))
        _set_rng(state['rng'])
    started = time.perf_counter()
    def save():
        elapsed = elapsed_before+time.perf_counter()-started
        acquisition = acquisition_before+(solver.acquisition_seconds if solver else 0.)
        raw = oracle.journal.read_bytes()
        current = dict(config=config, runtime=_batch_runtime(config), completed=oracle.succeeded,
                       reused_initial=oracle.reused_initial,
                       x=x.tolist(), y=y.tolist(), initial_unit_design=design.tolist(),
                       sobol_generated=engine.num_generated, rng=_rng_state(), hv=hv,
                       timing=dict(elapsed_seconds=elapsed, oracle_seconds=oracle.seconds,
                                   acquisition_seconds=acquisition, fit_seconds=fit_seconds),
                       journal=dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()), parent_checkpoint_sha256=parent)
        if config['method'] in _ACQUISITIONS:
            current[batch_key] = batches
        if gp_policy is not None:
            current['gp_fits'] = gp_fits
        _atomic_json(output/'checkpoint.json', dict(schema='libmoon.mobo.batch_checkpoint.v1', state=current, sha256=_digest(current)))
        np.savez(output/'observations.npz', x=x, y=y, reference=config['reference'], initial_unit_design=design.numpy())
        report = dict(**{k:config[k] for k in ('identity','method','seed','budget','initial','batch','reference','solver_options')},
                      completed=oracle.succeeded, attempted=oracle.attempted, failed=oracle.failed,
                      reused_initial=oracle.reused_initial,
                      new_attempted=oracle.attempted-oracle.reused_initial,
                      exact_duplicate_inputs=oracle.duplicates, hv=hv.copy(),
                      elapsed_seconds=elapsed, oracle_seconds=oracle.seconds, acquisition_seconds=acquisition,
                      fit_seconds=fit_seconds, other_seconds=elapsed-oracle.seconds-acquisition-fit_seconds,
                      other_seconds_includes='normalization, HV, and bookkeeping',
                      purpose='finite CPU engineering workflow, not performance ranking',
                      status='complete' if oracle.succeeded==config['budget'] else 'paused_at_query_batch_boundary',
                      remaining=config['budget']-oracle.attempted, checkpoint='checkpoint.json',
                      parent_checkpoint_sha256=parent)
        if config['method'] in _ACQUISITIONS:
            report[batch_key] = batches
        if config['method'] == 'mocobo' and len(y):
            from .mocobo import incumbent
            report['cover'] = incumbent(y, config['solver_options']['k'],
                                        batches[-1] if batches else None)
        if gp_policy is not None:
            report['gp_recovery_policy'] = gp_policy
        _atomic_json(output/'result.json', report)
        return report
    report = save()
    while oracle.succeeded < target:
        fit_boundary, fit_records = oracle.succeeded, None
        if oracle.succeeded == 0:
            unit = design
            new_x = torch.from_numpy(oracle.lbound)+(torch.from_numpy(oracle.ubound-oracle.lbound)*unit)
        elif config['method'] in _ACQUISITIONS:
            method = config['method']
            propose = _acquisition(method).propose
            step_start = time.perf_counter()
            span = oracle.ubound - oracle.lbound
            count = min(config['batch'], config['budget'] - oracle.succeeded)
            inputs = (x - oracle.lbound) / span
            args = count, config['solver_options'], [config['seed'], len(x)]
            if method == 'jes':
                unit, diagnostics = propose(inputs, y, count, config['solver_options'])
            elif method == 'mobo_osd':
                unit, diagnostics = propose(inputs, y, config['reference'], *args)
            elif method == 'stage_bo':
                unit, diagnostics = propose(inputs, y, *args, iteration=len(x) - config['initial'])
            else:
                unit, diagnostics = propose(inputs, y, *args, previous=batches[-1] if batches else None)
            fit_time = diagnostics.pop('fit_seconds')
            fit_seconds += fit_time
            acquisition_before += time.perf_counter() - step_start - fit_time
            batches.append(dict(start=len(x), **diagnostics))
            new_x = torch.from_numpy(np.clip(oracle.lbound + span * unit, oracle.lbound, oracle.ubound))
        elif solver is None:
            count = min(config['batch'], config['budget']-oracle.succeeded)
            unit = engine.draw(count).to(torch.float64)
            new_x = torch.from_numpy(oracle.lbound)+torch.from_numpy(oracle.ubound-oracle.lbound)*unit
        else:
            from libmoon.solver.mobo.methods.numerics import normalize_objectives
            from libmoon.solver.mobo.surrogate_models import GaussianProcess
            train_y = normalize_objectives(solver.y)
            solver.z = -.01*solver.y.new_ones((1, oracle.n_obj))
            solver.train_y_nds = train_y[solver.idx_nds[0]].clone()
            if gp_policy is None:
                solver.gps = GaussianProcess(oracle.n_var, oracle.n_obj)
            else:
                from .surrogate_models.line_search_recovery import adult_psldirhvei_gp, POLICY as ADULT_POLICY
                if gp_policy == ADULT_POLICY:
                    solver.gps, fit_records = adult_psldirhvei_gp(oracle.n_var, oracle.n_obj)
                else:
                    from .surrogate_models.precise_gp import projected_matern52_gp
                    solver.gps, fit_records = projected_matern52_gp(oracle.n_var, oracle.n_obj)
            fit_started = time.perf_counter()
            solver.gps.fit(solver.x.numpy(), train_y.numpy())
            fit_seconds += time.perf_counter() - fit_started
            new_x = solver._step(min(config['batch'], config['budget']-oracle.succeeded))
        if oracle.succeeded == 0 and 'initial_observations' in config:
            new_y = oracle.import_initial(new_x, config['initial_observations'], config['initial_source'])
        else:
            new_y = oracle.evaluate(new_x)
        if solver is not None:
            solver._record(new_x, new_y)
            x, y = solver.x.numpy(), solver.y.numpy()
        else:
            x = np.concatenate((x, new_x.numpy())); y = np.concatenate((y, new_y.numpy()))
        if fit_records is not None:
            gp_fits.append(dict(boundary=fit_boundary, objectives=fit_records))
        hv[str(oracle.succeeded)] = float(compute_hv(y, config['identity'], ref_point=config['reference']))
        report = save()
    return report


def run_bounded(callback, *, identity, bounds, n_obj, reference, output,
                method='dirhvego', seed=23, budget=12, initial=6, batch=2, stop_after=None,
                initial_design=None, initial_observations=None, initial_source=None,
                gp_recovery_policy=None, solver_options=None):
    """Run up to the total budget or pause at a complete query-batch boundary.

    A checkpoint saves observations, the original contract, CPU RNGs and Sobol
    position. GP state is derived: the unchanged core fits it afresh each batch.
    The caller's global random streams are restored when this call returns.
    ``initial_design`` optionally supplies ``initial x D`` points in [0,1].
    When supplied, a Sobol run starts its subsequent Sobol stream at index 0.
    DirHV-EGO can explicitly opt into a GP recovery policy; this option and
    each fit's status are saved in the checkpoint.
    """
    config = _contract(identity, bounds, n_obj, reference, method, seed, budget, initial, batch,
                       initial_design=initial_design, initial_observations=initial_observations,
                       initial_source=initial_source)
    _configure(config, solver_options)
    _bind_gp_recovery_policy(config, gp_recovery_policy)
    with _local_randomness():
        return _execute(callback, config, output, stop_after=stop_after)


def resume_bounded(callback, checkpoint, *, identity, bounds, n_obj, reference, output, stop_after=None):
    """Continue into a NEW directory without re-evaluating committed observations.

    Identity, bounds, objective count and reference must still match. Budget,
    method and seed come from the checkpoint. A changed journal (including an
    unresolved or failed attempt) is rejected, preventing silent query replay.
    External oracle-side state is not serialized; callbacks must retain their
    declared deterministic/stateless identity. Recovery is explicit, never automatic.
    """
    state, journal, parent = _read_checkpoint(checkpoint)
    c = state['config']
    expected = _contract(identity, bounds, n_obj, reference, c['method'], c['seed'], c['budget'],
                         c['initial'], c['batch'], initial_design=c.get('initial_unit_design'),
                         initial_observations=c.get('initial_observations'), initial_source=c.get('initial_source'))
    if c['method'] in _ACQUISITIONS:
        _configure(expected, c['solver_options'])
    _bind_gp_recovery_policy(expected, c.get('gp_recovery_policy'))
    if c != expected: raise ValueError('Resume oracle contract mismatch')
    with _local_randomness():
        return _execute(callback, c, output, stop_after=stop_after, state=state, journal=journal, parent=parent)
