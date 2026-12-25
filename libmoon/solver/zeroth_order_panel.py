"""Finite value-only ES-MGDA/Sobol runs with complete query-ledger recovery.

Uses existing VLMOP2, CommonQuadratic and the unchanged ES estimator/MGDA
composition. This is a bounded user workflow, not a recent-paper reproduction.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from libmoon.metrics import compute_hv
from libmoon.problem.synthetic.property_cases import make_property_case
from libmoon.solver.zeroth_order import VectorValueOracle, ZerothOrderMOO


def problem_spec(name):
    if name not in ('vlmop2', 'convex2'):
        raise ValueError('Choose vlmop2 or convex2')
    problem = make_property_case(name)
    return problem, dict(name=name, n_var=2, n_obj=2,
        oracle_id=f'libmoon.zeroth_order_panel.{name}.global_formula.v1',
        lower=problem.lbound.tolist(), upper=problem.ubound.tolist(),
        reference=[1.1, 1.1] if name == 'vlmop2' else [30., 30.],
        direction='minimize', probes='unclipped_global_formula',
        archive='only queried points within the decision box; all calls consume budget')


class FiniteValueRun:
    """All attempted vector calls are logged; any oracle failure blocks recovery."""
    schema = 'libmoon.zeroth_order_panel.v1'

    def __init__(self, problem='vlmop2', method='es_mgda', seed=901, query_budget=2000):
        if method not in ('es_mgda', 'sobol'):
            raise ValueError('Choose es_mgda or sobol')
        if type(seed) is not int or not 0 <= seed < 2**32 or type(query_budget) is not int or query_budget < 1:
            raise ValueError('An integer seed and positive integer query budget are required')
        self.problem, self.spec = problem_spec(problem)
        self.config = dict(problem=problem, method=method, seed=seed, query_budget=query_budget,
                           directions=16, sigma=.05, step_size=.08)
        self.ledger = []
        self.failed = False
        self.finished = False
        self.oracle = VectorValueOracle(self._value, 2, 2, self.spec['oracle_id'], query_budget)
        engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed)
        self.initial = self._scale(engine.draw(1, dtype=torch.float64).numpy())[0]
        if method == 'es_mgda':
            self.optimizer = ZerothOrderMOO(self.oracle, self.initial, seed=seed, directions=16,
                sigma=.05, step_size=.08, method='mgda', bounds=(self.spec['lower'], self.spec['upper']))
        else:
            self.optimizer = None
            self.oracle.value(self.initial[None], reporting=True)

    def _scale(self, unit):
        lo, hi = np.asarray(self.spec['lower']), np.asarray(self.spec['upper'])
        return lo + unit * (hi - lo)

    def _value(self, x):
        row = dict(query=self.oracle.queries, x=x[0].tolist(), status='attempted')
        self.ledger.append(row)
        try:
            y = np.asarray(self.problem.evaluate(x), dtype=np.float64)
            if y.shape != (1, 2) or not np.isfinite(y).all():
                raise ValueError('Invalid vector-oracle result')
        except Exception:
            self.failed = True
            row['status'] = 'failed'
            raise
        row.update(status='completed', objectives=y[0].tolist(),
                   feasible=bool(np.all(x >= self.spec['lower']) and np.all(x <= self.spec['upper'])))
        return y

    def step(self):
        if self.failed:
            raise RuntimeError('A failed oracle attempt requires inspection')
        if self.finished:
            return False
        if self.optimizer is not None:
            if not self.optimizer.step():
                self.finished = True
                return False
        else:
            if self.oracle.queries == self.oracle.query_budget:
                self.finished = True
                return False
            engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=self.config['seed'])
            engine.fast_forward(self.oracle.queries)
            x = self._scale(engine.draw(1, dtype=torch.float64).numpy())
            self.oracle.value(x, reporting=False)
        return True

    def run(self, *, pause_at_queries=None):
        if pause_at_queries is not None and (type(pause_at_queries) is not int or pause_at_queries < self.oracle.queries):
            raise ValueError('Pause boundary must not precede saved queries')
        while pause_at_queries is None or self.oracle.queries < pause_at_queries:
            if not self.step():
                break
        return self.summary()

    def state_dict(self):
        return copy.deepcopy(dict(schema=self.schema, spec=self.spec, config=self.config,
            initial=self.initial.tolist(), ledger=self.ledger, failed=self.failed, finished=self.finished,
            search_queries=self.oracle.search_queries, reporting_queries=self.oracle.reporting_queries,
            optimizer=None if self.optimizer is None else self.optimizer.state_dict()))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            json.dump(self.state_dict(), stream, indent=2, allow_nan=False)
        return path

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding='utf-8'))
        if state.get('schema') != cls.schema or state.get('failed') or any(r['status'] != 'completed' for r in state['ledger']):
            raise ValueError('Only a complete, successful saved boundary can resume')
        obj = cls.__new__(cls)
        obj.problem, obj.spec = problem_spec(state['config']['problem'])
        if obj.spec != state['spec']:
            raise ValueError('Problem definition changed')
        obj.config, obj.ledger = state['config'], state['ledger']
        obj.failed, obj.finished = False, state['finished']
        obj.initial = np.asarray(state['initial'], dtype=np.float64)
        obj.oracle = VectorValueOracle(obj._value, 2, 2, obj.spec['oracle_id'], obj.config['query_budget'])
        obj.oracle.search_queries = state['search_queries']
        obj.oracle.reporting_queries = state['reporting_queries']
        if [r['query'] for r in obj.ledger] != list(range(1, obj.oracle.queries + 1)):
            raise ValueError('Noncontiguous query ledger')
        if obj.oracle.queries > obj.oracle.query_budget:
            raise ValueError('Saved query budget exceeded')
        obj.optimizer = None
        if obj.config['method'] == 'es_mgda':
            obj.optimizer = ZerothOrderMOO.from_state_dict(state['optimizer'], obj._value,
                                                          expected_oracle_id=obj.spec['oracle_id'])
            obj.oracle = obj.optimizer.oracle
            if obj.oracle.queries != len(obj.ledger):
                raise ValueError('Optimizer/ledger count mismatch')
        elif obj.config['method'] != 'sobol':
            raise ValueError('Unknown saved method')
        return obj

    def summary(self):
        return dict(method=self.config['method'], problem=self.config['problem'], seed=self.config['seed'],
            status='failed' if self.failed else 'complete_budget_boundary' if self.finished else 'saved_prefix',
            query_budget=self.oracle.query_budget, actual_vector_queries=self.oracle.queries,
            unused_budget=self.oracle.query_budget-self.oracle.queries,
            optimizer_updates=0 if self.optimizer is None else self.optimizer.updates,
            search_queries=self.oracle.search_queries, reporting_queries=self.oracle.reporting_queries,
            failed_oracle_attempts=sum(r['status'] == 'failed' for r in self.ledger),
            feasible_queries=sum(r.get('feasible', False) for r in self.ledger),
            analytic_gradient_calls=0, objective_components_returned=2*self.oracle.queries,
            initial_x=self.initial.tolist(), configuration=self.config, problem_spec=self.spec)


def archive_metrics(state, queries=None):
    """HV of all feasible observed vectors at a declared query index."""
    count = len(state['ledger']) if queries is None else queries
    if type(count) is not int or not 1 <= count <= len(state['ledger']):
        raise ValueError('Query index outside saved ledger')
    values = np.asarray([r['objectives'] for r in state['ledger'][:count] if r['feasible']], dtype=np.float64)
    ordered = sorted(set(map(tuple, values)))
    front, best = [], np.inf
    for row in ordered:
        if row[1] < best:
            front.append(row)
            best = row[1]
    return dict(queries=count, feasible_queries=len(values), nondominated_count=len(front),
                nondominated_vectors=[list(r) for r in front], reference=state['spec']['reference'],
                hypervolume=float(compute_hv(np.asarray(front), ref_point=np.asarray(state['spec']['reference']))))


def verify_saved(path):
    """Recompute saved values without consuming the original search budget."""
    run = FiniteValueRun.load(path)
    before = run.state_dict()
    x = np.asarray([r['x'] for r in run.ledger]);y = np.asarray([r['objectives'] for r in run.ledger])
    np.testing.assert_array_equal(run.problem.evaluate(x), y)
    assert run.state_dict() == before
    return dict(status='passed_saved_value_replay', actual_vector_queries=len(x),
                diagnostic_vector_evaluations=len(x), diagnostic_gradient_calls=0,
                original_ledger_unchanged=True, file_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                archive=archive_metrics(before))
