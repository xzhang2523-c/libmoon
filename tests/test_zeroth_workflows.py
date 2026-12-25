"""Supported value-only budget and recovery checks for source distributions."""
import copy

import numpy as np
import pytest

from libmoon.solver.zeroth_order import VectorValueOracle, ZerothOrderMOO


def values(x):
    return np.stack([np.square(x + 1).sum(-1), np.square(x - 1).sum(-1)], axis=1)


def oracle(budget=100):
    return VectorValueOracle(values, 2, 2, "test.quadratic.v1", budget)


def test_value_only_query_budget_rng_and_reload(tmp_path):
    solver = ZerothOrderMOO(oracle(15), [0.2, -0.3], seed=12, directions=3)
    ambient = copy.deepcopy(np.random.get_state())
    solver.run(1)
    checkpoint = tmp_path / "state.json"
    solver.save(checkpoint)
    restored = ZerothOrderMOO.load(checkpoint, values, expected_oracle_id="test.quadratic.v1")
    assert restored.oracle.queries == 8
    solver.run(1)
    restored.run(1)
    assert restored.state_dict() == solver.state_dict()
    assert not restored.step()
    assert restored.oracle.queries == 15
    assert restored.oracle.search_queries == 12
    assert restored.oracle.reporting_queries == 3
    current = np.random.get_state()
    assert ambient[0] == current[0] and ambient[2:] == current[2:]
    np.testing.assert_array_equal(ambient[1], current[1])
    with pytest.raises(ValueError, match="identity"):
        ZerothOrderMOO.load(checkpoint, values, expected_oracle_id="other")


def test_probe_domain_and_ls_meaning():
    visited = []

    def record(x):
        visited.append(x.copy())
        return values(x)

    value_oracle = VectorValueOracle(record, 2, 2, "test.probes.v1", 10)
    solver = ZerothOrderMOO(value_oracle, [0., 0.], directions=2, sigma=10.,
                            method="ls", weights=[0.3, 0.7], bounds=([-1., -1.], [1., 1.]))
    solver.run(1)
    assert any(np.abs(x).max() > 1 for x in visited[1:-1])
    assert np.abs(solver.x).max() <= 1
    assert solver.history[-1]["coefficients"] == [0.3, 0.7]
