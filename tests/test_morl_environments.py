"""Contract tests for the seven explicitly named modern source migrations."""
import importlib.util
import json

import numpy as np
import pytest

from libmoon.problem.morl.pgmorl import ASSETS, ENVIRONMENTS, environment_contract, make_pgmorl


def test_source_task_catalog_and_bundled_asset_identity():
    rows=[environment_contract(name) for name in ENVIRONMENTS]
    assert len(rows)==7 and sum(r['max_episode_steps'] for r in rows)==4000
    assert [len(r['objectives']) for r in rows]==[2,2,2,2,2,2,3]
    assert 'y_velocity' in rows[3]['objectives'][1]
    assert all(not r['legacy_binary_equivalence'] for r in rows)
    assert all(len(r['xml_sha256'])==64 for r in rows)
    manifest=json.loads((ASSETS/'provenance.json').read_text())
    assert manifest['source_commit']==rows[0]['source_commit']


@pytest.mark.skipif(importlib.util.find_spec('mujoco') is None or importlib.util.find_spec('gymnasium') is None,
                    reason='optional morl extra')
def test_three_objective_hopper_action_clipping_and_finite_return():
    env=make_pgmorl('MO-Hopper-v3')
    try:
        observation,_=env.reset(seed=207)
        assert observation.shape==(11,)
        after,vector,terminated,truncated,info=env.step([100.,-100.,100.])
        np.testing.assert_array_equal(info['applied_action'],[2.,-2.,4.])
        assert vector.shape==(3,) and np.isfinite(vector).all() and np.isfinite(after).all()
        assert info['scalar_reward']==0. and not truncated
        assert isinstance(terminated,bool)
    finally: env.close()
