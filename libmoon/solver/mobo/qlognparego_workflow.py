"""Sequential random-scalarization qLogNParEGO with counted queries and recovery.

The acquisition is supplied by BoTorch. This module keeps its GP/MC settings,
observations, random streams and query journal at batch boundaries. Calling a
run beyond imported initial observations fits a GP and queries the callback.
"""
import hashlib
from contextlib import contextmanager
from importlib.metadata import version
import json
from pathlib import Path
import random
import time
import warnings
from types import SimpleNamespace

import numpy as np
import torch

from libmoon.metrics import compute_hv
from .bounded_workflow import (
    BudgetedOracle, _atomic_json, _boundary_target, _contract, _digest,
    _local_randomness, _rng_state, _runtime, _set_rng, _validate_success_journal,
)


def _load_backend():
    """Resolve the optional BoTorch feature without creating or fitting a model."""
    try:
        from botorch.acquisition.multi_objective.parego import qLogNParEGO
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from botorch.optim import optimize_acqf
        from botorch.sampling.normal import SobolQMCNormalSampler
        from botorch.utils.sampling import sample_simplex
        from gpytorch.mlls import ExactMarginalLogLikelihood
    except ImportError as error:
        raise ImportError('qLogNParEGO requires a BoTorch version with '
                          'qLogNParEGO (BoTorch >=0.11.1; checked with 0.11.3)') from error
    return SimpleNamespace(acquisition=qLogNParEGO,
        fit=fit_gpytorch_mll, gp=SingleTaskGP, standardize=Standardize,
        optimize=optimize_acqf, sampler=SobolQMCNormalSampler,
        simplex=sample_simplex, mll=ExactMarginalLogLikelihood)


def _maximization_data(observations, reference):
    """Convert LibMOON minimization values and reference exactly once."""
    y = torch.as_tensor(observations, dtype=torch.float64)
    ref = torch.as_tensor(reference, dtype=torch.float64)
    if (y.ndim != 2 or not y.shape[0] or y.shape[1] < 2
            or ref.shape != (y.shape[1],) or not torch.isfinite(y).all()
            or not torch.isfinite(ref).all()):
        raise ValueError('Finite N x M observations and M-vector reference required')
    return -y, -ref


def _build_acquisition(backend, model, x, weights, pending, *, mc_samples, sampler_seed):
    """Use the upstream defaults; the reference point is for reported HV only."""
    sampler = backend.sampler(sample_shape=torch.Size([mc_samples]), seed=sampler_seed)
    return backend.acquisition(model=model, X_baseline=x, scalarization_weights=weights,
                               X_pending=pending, sampler=sampler,
                               prune_baseline=False, cache_root=True)


def _device(options):
    device = torch.device(options['device'])
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('qLogNParEGO requested CUDA but CUDA is unavailable')
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError('qLogNParEGO CUDA index is unavailable')
        device = torch.device('cuda', index)
    return device


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@contextmanager
def _randomness(device):
    devices = [device.index] if device.type == 'cuda' else []
    with _local_randomness(), torch.random.fork_rng(devices=devices):
        yield


def _capture_rng(device):
    state = _rng_state()
    if device.type == 'cuda':
        state['cuda'] = torch.cuda.get_rng_state(device).tolist()
    return state


def _restore_rng(state, device):
    _set_rng(state)
    if device.type == 'cuda':
        torch.cuda.set_rng_state(torch.tensor(state['cuda'], dtype=torch.uint8), device)


def _select_qlognparego(unit_x, observations, reference, count, options):
    """Fit once, then select q=1 candidates with fresh weights and pending points."""
    backend = _load_backend()
    device = _device(options)
    _sync(device)
    tick = time.perf_counter()
    x = torch.as_tensor(unit_x, dtype=torch.float64, device=device)
    max_y, _ = _maximization_data(observations, reference)
    max_y = max_y.to(device)
    model = backend.gp(x, max_y, outcome_transform=backend.standardize(m=max_y.shape[1]))
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter('always')
        backend.fit(backend.mll(model.likelihood, model))
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite fitted GP parameters')
    _sync(device)
    fit_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    candidates = torch.empty((0, x.shape[1]), dtype=x.dtype, device=device)
    bounds = torch.stack((torch.zeros(x.shape[1], dtype=x.dtype, device=device),
                          torch.ones(x.shape[1], dtype=x.dtype, device=device)))
    trace = dict(device=str(device), fit_warnings=[str(w.message) for w in fit_warnings],
                 candidates=[])
    for index in range(count):
        # Record the realized weight stream; device runs are compared explicitly.
        weights = backend.simplex(d=max_y.shape[1], dtype=x.dtype, device='cpu').view(-1).to(device)
        sampler_seed = int(torch.randint(0, 2**31 - 1, (1,), device='cpu').item())
        acquisition = _build_acquisition(backend, model, x, weights,
            candidates if index else None, mc_samples=options['mc_samples'], sampler_seed=sampler_seed)
        with warnings.catch_warnings(record=True) as acq_warnings:
            warnings.simplefilter('always')
            point, value = backend.optimize(acq_function=acquisition, bounds=bounds, q=1,
                num_restarts=options['num_restarts'], raw_samples=options['raw_samples'],
                options={'maxiter': options['maxiter']}, sequential=False,
                retry_on_optimization_warning=False)
        if not torch.isfinite(value).all():
            raise FloatingPointError('Nonfinite optimized qLogNParEGO acquisition')
        candidates = torch.cat((candidates, point.detach()))
        trace['candidates'].append(dict(index=index, weights=weights.detach().cpu().tolist(),
            sampler_seed=sampler_seed, pending_count=index,
            log_acquisition=float(value.detach().cpu().item()),
            warnings=[str(w.message) for w in acq_warnings]))
    unit = candidates.detach().cpu().numpy()
    if (unit.shape != (count, x.shape[1]) or not np.isfinite(unit).all()
            or (unit < 0).any() or (unit > 1).any()):
        raise ValueError('qLogNParEGO returned invalid unit-cube candidates')
    _sync(device)
    return unit, fit_seconds, time.perf_counter() - tick, trace


def _config(identity, bounds, n_obj, reference, seed, budget, batch,
            initial_design, initial_observations, initial_source, solver_options):
    design = np.asarray(initial_design, dtype=np.float64)
    if design.ndim != 2:
        raise ValueError('Initial unit design must be a matrix')
    config = _contract(identity, bounds, n_obj, reference, 'sobol', seed, budget,
        len(design), batch, initial_design=design, initial_observations=initial_observations,
        initial_source=initial_source)
    options = dict(mc_samples=128, num_restarts=10, raw_samples=512, maxiter=200, device='cpu')
    if solver_options is not None:
        if not isinstance(solver_options, dict) or set(solver_options) - set(options):
            raise ValueError('Unknown qLogNParEGO options')
        options.update(solver_options)
    if any(type(options[k]) is not int or options[k] < 1
           for k in ('mc_samples', 'num_restarts', 'raw_samples', 'maxiter')):
        raise ValueError('qLogNParEGO options must be positive integers')
    if options['raw_samples'] < options['num_restarts']:
        raise ValueError('qLogNParEGO raw samples must cover its restart count')
    if not isinstance(options['device'], str):
        raise ValueError('qLogNParEGO device must be cpu or cuda[:index]')
    try:
        device = torch.device(options['device'])
    except (RuntimeError, ValueError) as error:
        raise ValueError('qLogNParEGO device must be cpu or cuda[:index]') from error
    if device.type not in ('cpu', 'cuda') or (device.type == 'cpu' and device.index is not None):
        raise ValueError('qLogNParEGO device must be cpu or cuda[:index]')
    options['device'] = str(_device(options))
    config.update(method='qlognparego', solver_options=options)
    return config


def _identity(options):
    # The GP is refit from stored observations at the next batch. Bind the
    # numerical stack and the implementation that interprets those observations.
    path = Path(__file__).resolve()
    device = _device(options)
    hardware = {'device': str(device), 'threads': torch.get_num_threads()}
    if device.type == 'cuda':
        hardware.update(name=torch.cuda.get_device_name(device),
                        capability=list(torch.cuda.get_device_capability(device)),
                        cuda=torch.version.cuda)
    return dict(base=_runtime(), gpytorch=version('gpytorch'), hardware=hardware,
                qlognparego_source=hashlib.sha256(path.read_bytes()).hexdigest())


def _read_checkpoint(path):
    path = Path(path)
    envelope = json.loads(path.read_text(encoding='utf-8'))
    state = envelope['state']
    if envelope.get('schema') != 'libmoon.qlognparego.v1' or envelope.get('sha256') != _digest(state):
        raise ValueError('Unsupported or corrupted qLogNParEGO checkpoint')
    if state['runtime'] != _identity(state['config']['solver_options']):
        raise ValueError('qLogNParEGO checkpoint numerical runtime or implementation changed')
    raw = (path.parent / 'queries.jsonl').read_bytes()
    if (len(raw) != state['journal']['bytes']
            or hashlib.sha256(raw).hexdigest() != state['journal']['sha256']):
        raise ValueError('Journal changed after checkpoint; outstanding or failed query cannot replay')
    _validate_success_journal(raw, state)
    return state, raw, envelope['sha256']


def _execute(callback, config, output, *, stop_after, state=None, journal=None, parent=None):
    completed = 0 if state is None else state['completed']
    target = _boundary_target(config, stop_after, completed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    device = _device(config['solver_options'])
    torch.random.default_generator.manual_seed(config['seed'])
    if device.type == 'cuda':
        with torch.cuda.device(device):
            torch.cuda.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    random.seed(config['seed'])
    oracle = BudgetedOracle(callback, identity=config['identity'], bounds=config['bounds'],
        n_obj=config['n_obj'], budget=config['budget'], journal=output / 'queries.jsonl')
    design = np.asarray(config['initial_unit_design'], dtype=np.float64)
    x = np.empty((0, oracle.n_var), dtype=np.float64)
    y = np.empty((0, oracle.n_obj), dtype=np.float64)
    hv = {}
    acquisition_batches = []
    elapsed_before = fit_seconds = acquisition_seconds = 0.
    if state is not None:
        (output / 'queries.jsonl').write_bytes(journal)
        x = np.asarray(state['x'], dtype=np.float64).reshape(-1, oracle.n_var)
        y = np.asarray(state['y'], dtype=np.float64).reshape(-1, oracle.n_obj)
        oracle.attempted = oracle.succeeded = completed
        oracle.reused_initial = state['reused_initial']
        oracle.seen = {row.tobytes() for row in x}
        oracle.duplicates = completed - len(oracle.seen)
        oracle.seconds = state['timing']['oracle_seconds']
        hv = state['hv'].copy()
        elapsed_before = state['timing']['elapsed_seconds']
        fit_seconds = state['timing']['fit_seconds']
        acquisition_seconds = state['timing']['acquisition_seconds']
        acquisition_batches = state['acquisition_batches'].copy()
        _restore_rng(state['rng'], device)
    started = time.perf_counter()

    def save():
        elapsed = elapsed_before + time.perf_counter() - started
        raw = oracle.journal.read_bytes()
        timing = dict(elapsed_seconds=elapsed, oracle_seconds=oracle.seconds,
                      fit_seconds=fit_seconds, acquisition_seconds=acquisition_seconds)
        current = dict(config=config, runtime=_identity(config['solver_options']), completed=oracle.succeeded,
            reused_initial=oracle.reused_initial, x=x.tolist(), y=y.tolist(), rng=_capture_rng(device),
            acquisition_batches=acquisition_batches.copy(),
            hv=hv.copy(), timing=timing,
            journal=dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
            parent_checkpoint_sha256=parent)
        if state is not None and 'execution_transition' in state:
            current['execution_transition'] = state['execution_transition']
        _atomic_json(output / 'checkpoint.json', dict(schema='libmoon.qlognparego.v1',
                                                      state=current, sha256=_digest(current)))
        report = dict(**{k: config[k] for k in ('identity', 'method', 'seed', 'budget',
                      'initial', 'batch', 'reference', 'solver_options')},
            completed=oracle.succeeded, attempted=oracle.attempted, failed=oracle.failed,
            reused_initial=oracle.reused_initial,
            new_attempted=oracle.attempted - oracle.reused_initial,
            exact_duplicate_inputs=oracle.duplicates, hv=hv.copy(), **timing,
            status='complete' if oracle.succeeded == config['budget'] else 'paused_at_query_batch_boundary',
            remaining=config['budget'] - oracle.attempted, checkpoint='checkpoint.json',
            parent_checkpoint_sha256=parent)
        _atomic_json(output / 'result.json', report)
        return report

    report = save()
    phase = 'initial_observations'
    try:
        while oracle.succeeded < target:
            if oracle.succeeded == 0:
                new_x = oracle.lbound + (oracle.ubound - oracle.lbound) * design
            else:
                phase = 'gp_fit_and_acquisition'
                unit_x = (x - oracle.lbound) / (oracle.ubound - oracle.lbound)
                count = min(config['batch'], config['budget'] - oracle.succeeded)
                unit, fit_elapsed, acq_elapsed, trace = _select_qlognparego(
                    unit_x, y, config['reference'], count, config['solver_options'])
                fit_seconds += fit_elapsed
                acquisition_seconds += acq_elapsed
                acquisition_batches.append(dict(completed_before=oracle.succeeded, **trace))
                new_x = oracle.lbound + (oracle.ubound - oracle.lbound) * unit
            phase = 'oracle'
            if oracle.succeeded == 0 and 'initial_observations' in config:
                new_y = oracle.import_initial(new_x, config['initial_observations'], config['initial_source'])
            else:
                new_y = oracle.evaluate(new_x)
            x = np.concatenate((x, new_x))
            y = np.concatenate((y, new_y))
            phase = 'saved_objective_hypervolume'
            hv[str(oracle.succeeded)] = float(compute_hv(y, config['identity'], ref_point=config['reference']))
            report = save()
    except Exception as error:
        _atomic_json(output / 'failure.json', dict(phase=phase, completed=oracle.succeeded,
            attempted=oracle.attempted, error_type=type(error).__name__, error=str(error)))
        raise
    return report


def run_qlognparego(callback, *, identity, bounds, n_obj, reference, output, seed, budget,
                  batch, initial_design, stop_after=None, solver_options=None,
                  initial_observations=None, initial_source=None):
    config = _config(identity, bounds, n_obj, reference, seed, budget, batch, initial_design,
                     initial_observations, initial_source, solver_options)
    with _randomness(_device(config['solver_options'])):
        return _execute(callback, config, output, stop_after=stop_after)


def resume_qlognparego(callback, checkpoint, *, identity, bounds, n_obj, reference,
                     output, stop_after=None):
    state, journal, parent = _read_checkpoint(checkpoint)
    c = state['config']
    expected = _config(identity, bounds, n_obj, reference, c['seed'], c['budget'], c['batch'],
        c['initial_unit_design'], c.get('initial_observations'), c.get('initial_source'),
        c['solver_options'])
    if expected != c:
        raise ValueError('qLogNParEGO checkpoint contract differs')
    with _randomness(_device(c['solver_options'])):
        return _execute(callback, c, output, stop_after=stop_after,
                        state=state, journal=journal, parent=parent)


def bridge_qlognparego_checkpoint(checkpoint, *, output, device,
                                  expected_source_runtime, expected_source_digest):
    """Bind a validated complete-batch prefix to an explicitly different runtime.

    The source must first pass its original native reader. No observations or
    queries are added here; future trajectories across numerical runtimes are
    not represented as bitwise equivalent.
    """
    checkpoint = Path(checkpoint)
    envelope = json.loads(checkpoint.read_text(encoding='utf-8'))
    state = envelope['state']
    if (envelope.get('schema') != 'libmoon.qlognparego.v1'
            or envelope.get('sha256') != _digest(state)
            or envelope['sha256'] != expected_source_digest
            or state['runtime'] != expected_source_runtime):
        raise ValueError('Bridge source identity differs from native-reader receipt')
    if state['config']['method'] != 'qlognparego':
        raise ValueError('Only qLogNParEGO checkpoints can be bridged')
    journal = (checkpoint.parent / 'queries.jsonl').read_bytes()
    if (len(journal) != state['journal']['bytes']
            or hashlib.sha256(journal).hexdigest() != state['journal']['sha256']):
        raise ValueError('Bridge source journal changed or has unresolved attempts')
    _validate_success_journal(journal, state)
    c = state['config']
    options = dict(c['solver_options'], device=device)
    config = _config(c['identity'], c['bounds'], c['n_obj'], c['reference'],
        c['seed'], c['budget'], c['batch'], c['initial_unit_design'],
        c.get('initial_observations'), c.get('initial_source'), options)
    target = _device(config['solver_options'])
    copied = json.loads(json.dumps(state))
    with _randomness(target):
        _set_rng(state['rng'])
        if target.type == 'cuda':
            with torch.cuda.device(target):
                torch.cuda.manual_seed(c['seed'])
        copied.update(config=config, runtime=_identity(config['solver_options']),
                      rng=_capture_rng(target), parent_checkpoint_sha256=envelope['sha256'])
    transition = dict(source_checkpoint=str(checkpoint.resolve()), source_digest=envelope['sha256'],
        source_runtime=state['runtime'], target_runtime=copied['runtime'],
        retained_observations=state['completed'], source_timing=state['timing'],
        new_oracle_queries=0, future_cross_runtime_trajectory_equivalence=False)
    copied['execution_transition'] = transition
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'queries.jsonl').write_bytes(journal)
    _atomic_json(output / 'checkpoint.json', dict(schema='libmoon.qlognparego.v1',
                                                  state=copied, sha256=_digest(copied)))
    _atomic_json(output / 'EXECUTION_TRANSITION.json', transition)
    _read_checkpoint(output / 'checkpoint.json')
    return transition
