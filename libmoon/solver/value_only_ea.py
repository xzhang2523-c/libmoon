"""Budgeted value-only evolutionary optimization and Sobol sampling.

Use pymoo or independent LibMOON implementations of published algorithms.
JSON recovery reconstructs their ask/tell state using saved objective vectors;
it never calls the objective while loading, including for MOEA/D's generator.
"""
from importlib.metadata import version
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import qmc

from libmoon.solver.moea.backend import (
    MOEA_BACKENDS, MOEA_METHODS, canonical_method, make_algorithm, reference_settings,
)
from libmoon.solver.mobo.bounded_workflow import (
    BudgetedOracle, _atomic_json, _digest, _validate_success_journal,
)


def _backend_version(backend="pymoo"):
    if backend == "libmoon":
        return {name: version(name) for name in ("numpy", "scipy")}
    import pymoo
    from packaging.version import Version
    if not Version('0.6.2') <= Version(pymoo.__version__) < Version('0.7'):
        raise ImportError('Value-only EA requires libmoon[value-only-ea] (pymoo>=0.6.2,<0.7)')
    return {name: version(name) for name in ('numpy', 'scipy', 'pymoo')}


def _plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_plain(v) for v in value]
    return value


def paired_initial_design(n_var, population_size=15, seed=0):
    """Same scrambled Sobol initial population for every method of one seed."""
    if type(n_var) is not int or n_var < 1 or type(population_size) is not int or population_size < 2:
        raise ValueError('Positive dimension and population size >=2 required')
    return qmc.Sobol(n_var, scramble=True, seed=seed).random_base2(
        int(math.ceil(math.log2(population_size))))[:population_size]


def _search(config):
    if config.get("backend", "pymoo") == "libmoon":
        from libmoon.solver.moea.native import NativeMOEA

        return NativeMOEA(config)
    return _AskTell(config)


class _AskTell:
    def __init__(self, config):
        from pymoo.core.problem import Problem
        from pymoo.core.termination import NoTermination
        self.config = config
        self.asked = None
        self.algorithm = None
        self.sobol_index = 0
        if config['method'] == 'sobol':
            self.sequence = qmc.Sobol(config['n_var'], scramble=True, seed=config['seed']).random_base2(
                int(math.ceil(math.log2(config['budget']))))[:config['budget']]
            self.sequence[:config['population_size']] = config['initial_unit_design']
            return
        self.problem = Problem(n_var=config['n_var'], n_obj=config['n_obj'],
                               n_ieq_constr=config.get('n_cons', 0),
                               xl=np.zeros(config['n_var']), xu=np.ones(config['n_var']))
        initial = np.asarray(config['initial_unit_design'], dtype=np.float64)
        algorithm = make_algorithm(config, initial)
        termination = NoTermination()
        if config['method'] == 'rvea':
            from pymoo.termination.max_gen import MaximumGenerationTermination

            # RVEA uses the horizon in its angle penalty and adaptation rule.
            termination = MaximumGenerationTermination(math.ceil(config['budget'] / config['population_size']))
        algorithm.setup(self.problem, termination=termination, seed=config['seed'], verbose=False)
        self.algorithm = algorithm

    def ask(self):
        if self.asked is not None: raise RuntimeError('Previous proposal not told')
        if self.algorithm is None:
            x = self.sequence[self.sobol_index:self.sobol_index+1].copy()
            self.asked = True
        else:
            self.asked = self.algorithm.ask()
            if self.asked is None: raise RuntimeError('Backend stopped before the query budget')
            x = np.atleast_2d(self.asked.get('X')).astype(np.float64)
        if not len(x) or x.shape[1] != self.config['n_var'] or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
            raise ValueError('Backend proposed an invalid unit-cube point')
        return x

    def tell(self, raw_y, constraints=None):
        if self.asked is None: raise RuntimeError('No pending proposal')
        if self.algorithm is None:
            self.sobol_index += 1
        else:
            from pymoo.problems.static import StaticProblem
            y = (np.asarray(raw_y) - np.asarray(self.config['objective_offset'])) / np.asarray(self.config['objective_scale'])
            fields = {} if constraints is None else {'G': constraints}
            static = StaticProblem(self.problem, F=y, **fields)
            self.algorithm.evaluator.eval(static, self.asked)
            self.algorithm.tell(infills=self.asked)
        self.asked = None

    @property
    def n_eval(self):
        return self.algorithm.evaluator.n_eval if self.algorithm else self.sobol_index

    def witness(self):
        if self.algorithm is None: return {'sobol_index': self.sobol_index}
        a = self.algorithm
        return _plain(dict(population_x=[] if a.pop is None else a.pop.get('X'),
            population_f=[] if a.pop is None else a.pop.get('F'),
            rng=a.random_state.bit_generator.state, n_iter=a.n_iter, n_eval=a.evaluator.n_eval,
            ideal=getattr(a, 'ideal', None)))


def _configuration(identity, bounds, n_obj, reference, method, seed, budget,
                   population_size, reference_partitions, initial_design,
                   objective_offset, objective_scale, ref_points=None, backend="pymoo"):
    bounds = np.asarray(bounds, dtype=np.float64)
    if (bounds.ndim != 2 or bounds.shape[0] != 2 or bounds.shape[1] < 1 or
            not np.isfinite(bounds).all() or (bounds[0] >= bounds[1]).any()):
        raise ValueError('Finite ordered 2 x D bounds required')
    if backend not in MOEA_BACKENDS:
        raise ValueError(f"Choose a backend from {MOEA_BACKENDS}")
    method = canonical_method(method)
    if backend == "libmoon" and method == "sobol":
        raise ValueError("Sobol is a sampling baseline. Omit the evolutionary backend option.")
    if method not in (*MOEA_METHODS, 'sobol'):
        raise ValueError(f"Choose one of {(*MOEA_METHODS, 'sobol')}")
    if (not isinstance(identity, str) or not identity or type(n_obj) is not int or n_obj < 2 or
            type(seed) is not int or not 0 <= seed < 2**32 or type(budget) is not int or
            type(population_size) is not int or population_size < 2 or budget < population_size):
        raise ValueError('Valid identity, objectives, seed and budget >= population required')
    reference = np.asarray(reference, dtype=np.float64)
    offset = np.zeros(n_obj) if objective_offset is None else np.asarray(objective_offset, dtype=np.float64)
    scale = np.ones(n_obj) if objective_scale is None else np.asarray(objective_scale, dtype=np.float64)
    if any(x.shape != (n_obj,) or not np.isfinite(x).all() for x in (reference, offset, scale)) or (scale <= 0).any():
        raise ValueError('Finite objective reference/offset and positive scale required')
    if initial_design is None: initial_design = paired_initial_design(bounds.shape[1], population_size, seed)
    initial = np.asarray(initial_design, dtype=np.float64)
    if initial.shape != (population_size, bounds.shape[1]) or not np.isfinite(initial).all() or (initial < 0).any() or (initial > 1).any():
        raise ValueError('Initial design must be population_size x D in the unit cube')
    reference_partitions, search_options = reference_settings(
        method, n_obj, population_size, reference_partitions, ref_points)
    options = {
        'nsga2': dict(selection='rank_and_crowding', SBX_probability=.9, SBX_eta=15, PM_eta=20),
        'moead': dict(decomposition='tchebycheff', n_neighbors=min(10, population_size),
                      neighbor_mating_probability=.9, SBX_probability=1., SBX_eta=20, PM_eta=20),
        'smsemoa': dict(selection='least_hypervolume_contribution', n_offsprings=1, normalize=True),
        'sobol': dict(sampling='scrambled_sobol'),
    }
    if backend == "libmoon":
        if method == "moead":
            options[method]["SBX_eta"] = 15
        if method == "smsemoa":
            options[method]["survival_reference"] = 1.1
    return dict(backend=backend, identity=identity, bounds=bounds.tolist(), n_var=bounds.shape[1], n_obj=n_obj,
        reference=reference.tolist(), objective_offset=offset.tolist(), objective_scale=scale.tolist(),
        method=method, seed=seed, budget=budget, population_size=population_size,
        reference_partitions=reference_partitions, initial_unit_design=initial.tolist(),
        implementation=f"{backend}_ask_tell.v1",
        method_options=options.get(method, search_options))


def _execute(callback, config, output, stop_after=None, state=None, journal=None, parent=None):
    runtime = _backend_version(config.get("backend", "pymoo"))
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    completed = 0 if state is None else state['completed']
    target = config['budget'] if stop_after is None else stop_after
    if type(target) is not int or not completed <= target <= config['budget']:
        raise ValueError('Stop boundary must be within the remaining query budget')
    oracle = BudgetedOracle(callback, identity=config['identity'], bounds=config['bounds'],
        n_obj=config['n_obj'], budget=config['budget'], journal=output/'queries.jsonl')
    backend = _search(config)
    batches = []; pending = None; pending_y = []; x = []; y = []
    previous_seconds = 0.; reconstruction_seconds = 0.
    if state is not None:
        tick = time.perf_counter()
        for batch in state['batches']:
            actual = backend.ask()
            if not np.array_equal(actual, np.asarray(batch['unit_x'])):
                raise ValueError('Saved backend proposal differs during recovery')
            backend.tell(batch['raw_y'])
        pending = state['pending_unit_x']; pending_y = state['pending_raw_y'].copy()
        if pending is not None:
            if not np.array_equal(backend.ask(), np.asarray(pending)):
                raise ValueError('Pending proposal differs during recovery')
        if backend.witness() != state['backend_witness']:
            raise ValueError('Reconstructed population or random stream differs')
        reconstruction_seconds = time.perf_counter() - tick
        (output/'queries.jsonl').write_bytes(journal)
        batches = state['batches'].copy(); x = state['x'].copy(); y = state['y'].copy()
        oracle.attempted = oracle.succeeded = completed
        oracle.seconds = state['timing']['oracle_seconds']
        oracle.seen = {np.asarray(row,dtype=np.float64).tobytes() for row in x}
        oracle.duplicates = completed - len(oracle.seen)
        previous_seconds = state['timing']['elapsed_seconds']
    start = time.perf_counter()

    def save():
        raw = (output/'queries.jsonl').read_bytes()
        current = dict(config=config, runtime=runtime, completed=oracle.succeeded,
            reused_initial=0, x=x, y=y, batches=batches, pending_unit_x=pending,
            pending_raw_y=pending_y, backend_witness=backend.witness(),
            timing=dict(elapsed_seconds=previous_seconds+reconstruction_seconds+time.perf_counter()-start,
                oracle_seconds=oracle.seconds,reconstruction_seconds=reconstruction_seconds),
            journal=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),
            parent_checkpoint_sha256=parent)
        _atomic_json(output/'checkpoint.json',dict(schema='libmoon.value_only_ea.v1',state=current,sha256=_digest(current)))
        report=dict(backend=config.get("backend", "pymoo"), identity=config['identity'],method=config['method'],seed=config['seed'],
            completed=oracle.succeeded,attempted=oracle.attempted,failed=oracle.failed,
            budget=config['budget'],remaining=config['budget']-oracle.attempted,
            duplicates=oracle.duplicates,backend_evaluations=backend.n_eval,
            pending_evaluated=len(pending_y),reporting_queries=0,
            objective_components=oracle.succeeded*config['n_obj'],gradient_calls=0,
            complete=oracle.succeeded==config['budget'],timing=current['timing'])
        _atomic_json(output/'result.json',report)
        return report

    try:
        while oracle.succeeded < target:
            if pending is None:
                pending = backend.ask().tolist(); pending_y = []
            first = len(pending_y)
            count = min(len(pending)-first,target-oracle.succeeded)
            unit = np.asarray(pending[first:first+count],dtype=np.float64)
            bounds = np.asarray(config['bounds'])
            physical = bounds[0] + unit*(bounds[1]-bounds[0])
            values = oracle.evaluate(physical)
            x.extend(physical.tolist()); y.extend(values.tolist()); pending_y.extend(values.tolist())
            if len(pending_y) == len(pending):
                backend.tell(pending_y)
                batches.append(dict(unit_x=pending,raw_y=pending_y))
                pending = None; pending_y = []
            save()
        return save()
    except Exception as error:
        _atomic_json(output/'failure.json',dict(error_type=type(error).__name__,error=str(error),
            attempted=oracle.attempted,succeeded=oracle.succeeded,failed=oracle.failed,
            automatic_retry=False))
        raise


def run_value_only(callback, *, identity, bounds, n_obj, reference, output,
                   method='nsga2', seed=0, budget=300, population_size=15,
                   reference_partitions=None, initial_design=None,
                   objective_offset=None, objective_scale=None, stop_after=None, ref_points=None, backend="pymoo"):
    """Optimize a deterministic physical-coordinate N x D -> N x M callback.

    Choose backend="libmoon" for native MOEA search, or "pymoo" for the original backend.
    Every initial, duplicate or failed vector attempt spends query budget.
    The backend sees unit decision coordinates and the declared affine objective
    transform. For R-NSGA-II/III, ref_points uses the transformed coordinates.
    The journal always preserves raw physical x and raw objective y.
    """
    config = _configuration(identity,bounds,n_obj,reference,method,seed,budget,
        population_size,reference_partitions,initial_design,objective_offset,objective_scale,ref_points,backend)
    return _execute(callback,config,output,stop_after)


def resume_value_only(callback, checkpoint, *, identity, output, stop_after=None):
    """Rebuild saved backend state without querying the callback, then continue."""
    checkpoint = Path(checkpoint)
    envelope = json.loads(checkpoint.read_text(encoding='utf-8'))
    state = envelope['state']; config = state['config']
    if envelope.get('schema') != 'libmoon.value_only_ea.v1' or envelope.get('sha256') != _digest(state):
        raise ValueError('Unsupported or corrupt value-only checkpoint')
    if config['identity'] != identity: raise ValueError('Oracle identity changed')
    if state['runtime'] != _backend_version(config.get("backend", "pymoo")): raise ValueError('Value-only numerical runtime changed')
    raw = (checkpoint.parent/'queries.jsonl').read_bytes()
    if len(raw) != state['journal']['bytes'] or hashlib.sha256(raw).hexdigest() != state['journal']['sha256']:
        raise ValueError('Journal differs from the last committed boundary; inspect outstanding attempts')
    _validate_success_journal(raw,state)
    return _execute(callback,config,output,stop_after,state,raw,envelope['sha256'])


def observed_front(checkpoint):
    """Nondominated queried vectors only; no objective or model evaluation."""
    envelope = json.loads(Path(checkpoint).read_text(encoding='utf-8'))
    state = envelope['state']
    if envelope.get('schema') != 'libmoon.value_only_ea.v1' or envelope.get('sha256') != _digest(state):
        raise ValueError('Unsupported or corrupt value-only checkpoint')
    return _front_from_observations(state['config'], state['x'], state['y'])


def _front_from_observations(config, x, y):
    """Use the same nondominated archive and HV definition for both workflows."""
    raw = np.asarray(y, dtype=np.float64)
    if not len(raw): raise ValueError('No successful observations')
    values = (raw-np.asarray(config['objective_offset']))/np.asarray(config['objective_scale'])
    unique,indices = np.unique(values,axis=0,return_index=True)
    reference = (np.asarray(config['reference'])-np.asarray(config['objective_offset']))/np.asarray(config['objective_scale'])
    if config.get("backend") == "libmoon":
        from libmoon.solver.moea.native_ops import hypervolume, nondominated

        front_indices = nondominated(unique)
        volume = hypervolume(unique[front_indices], reference)
    else:
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
        from pymoo.indicators.hv import HV

        front_indices = NonDominatedSorting().do(unique, only_non_dominated_front=True)
        volume = HV(ref_point=reference)(unique[front_indices])
    front = unique[front_indices]
    return dict(queries=len(raw),reference=reference.tolist(),direction='minimize',
        hypervolume=float(volume),nondominated_count=len(front),
        unique_objective_vectors=len(unique),objective_vectors=raw[indices[front_indices]].tolist(),
        physical_x=np.asarray(x)[indices[front_indices]].tolist(),
        normalized_vectors=front.tolist(),reference_region_points=int(np.all(front<reference,axis=1).sum()),
        archive='all successful queried nondominated vectors; no additional reporting calls')
