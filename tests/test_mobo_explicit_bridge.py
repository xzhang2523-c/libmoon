import json

import numpy as np
import pytest
import torch

pytest.importorskip('botorch')
from libmoon.solver.mobo.unified_workflow import run_mobo, resume_mobo
from libmoon.solver.mobo.upstream_workflow import bridge_upstream_checkpoint


DESIGN=np.array([[.1,.2],[.3,.7],[.6,.4],[.9,.8]])
COMMON=dict(identity='bridge-test',bounds=[[0.,0.],[1.,1.]],n_obj=2,reference=[3.,3.])

def values(x):
    return np.column_stack((np.sum(x*x,axis=1),np.sum((x-.5)**2,axis=1)))


@pytest.mark.parametrize('method',['qlognparego','psldirhvei','pslmobo'])
def test_explicit_bridge_preserves_query_prefix_and_rejects_changed_journal(tmp_path,method):
    torch.set_num_threads(1)
    if method=='qlognparego':
        pytest.importorskip('botorch.acquisition.multi_objective.parego')
        from libmoon.solver.mobo.qlognparego_workflow import bridge_qlognparego_checkpoint
        bridge=lambda cp,**kw:bridge_qlognparego_checkpoint(cp,device='cpu',**kw)
        options=dict(mc_samples=8,num_restarts=1,raw_samples=4,maxiter=4)
    else:
        bridge=bridge_upstream_checkpoint
        options=dict(n_steps=2,n_pref_update=4,n_candidate=6)
    calls=[]
    def counted(x):calls.extend(x.tolist());return values(x)
    run_mobo(counted,**COMMON,method=method,seed=3,budget=6,batch=2,
             initial_design=DESIGN,initial_observations=values(DESIGN),
             initial_source='fixture',solver_options=options,output=tmp_path/'source',stop_after=4)
    source=tmp_path/'source/checkpoint.json';journal=tmp_path/'source/queries.jsonl'
    original=source.read_bytes();raw=journal.read_bytes();envelope=json.loads(original);state=envelope['state']
    kwargs=dict(expected_source_runtime=state['runtime'],expected_source_digest=envelope['sha256'])
    with pytest.raises(ValueError,match='identity'):
        bridge(source,output=tmp_path/'bad-id',**dict(kwargs,expected_source_digest='incorrect'))
    assert not (tmp_path/'bad-id').exists()
    journal.write_bytes(raw+b' ')
    with pytest.raises(ValueError,match='journal'):
        bridge(source,output=tmp_path/'bad-journal',**kwargs)
    assert not (tmp_path/'bad-journal').exists()
    journal.write_bytes(raw)
    transition=bridge(source,output=tmp_path/'bridge',**kwargs)
    assert transition['retained_observations']==4 and transition['new_oracle_queries']==0
    assert transition['future_cross_runtime_trajectory_equivalence'] is False
    assert source.read_bytes()==original and (tmp_path/'bridge/queries.jsonl').read_bytes()==raw
    assert calls==[]
    final=resume_mobo(counted,tmp_path/'bridge/checkpoint.json',**COMMON,output=tmp_path/'resumed')
    assert len(calls)==2 and final['completed']==6 and final['reused_initial']==4
    saved=json.loads((tmp_path/'resumed/checkpoint.json').read_text())['state']
    assert saved['execution_transition']==transition
    np.testing.assert_array_equal(saved['x'][:4],DESIGN)
    np.testing.assert_array_equal(saved['y'][:4],values(DESIGN))


def test_adult_line_search_policy_is_bound_on_explicit_transition(tmp_path):
    from libmoon.solver.mobo.bounded_workflow import _digest
    from libmoon.solver.mobo.surrogate_models.line_search_recovery import ADULT_ORACLE, POLICY

    torch.set_num_threads(1)
    common = dict(COMMON, identity=ADULT_ORACLE)
    run_mobo(values, **common, method='psldirhvei', seed=0, budget=6, batch=2,
             initial_design=DESIGN, initial_observations=values(DESIGN), initial_source='fixture',
             solver_options=dict(n_steps=2, n_pref_update=4, n_candidate=6),
             output=tmp_path/'source', stop_after=4)
    path = tmp_path/'source/checkpoint.json'
    envelope = json.loads(path.read_text())
    state = envelope['state']
    assert state['config'].pop('gp_recovery_policy') == POLICY
    del state['gp_fits']
    envelope['sha256'] = _digest(state)
    path.write_text(json.dumps(envelope))
    kwargs = dict(expected_source_runtime=state['runtime'], expected_source_digest=envelope['sha256'])
    with pytest.raises(ValueError, match='explicit checkpoint transition'):
        bridge_upstream_checkpoint(path, output=tmp_path/'implicit', **kwargs)
    assert not (tmp_path/'implicit').exists()
    transition = bridge_upstream_checkpoint(path, output=tmp_path/'bound',
                                            enable_adult_gp_recovery=True, **kwargs)
    assert transition['gp_recovery_policy'] == POLICY
    final = resume_mobo(values, tmp_path/'bound/checkpoint.json', **common, output=tmp_path/'resumed')
    saved = json.loads((tmp_path/'resumed/checkpoint.json').read_text())['state']
    assert final['completed'] == 6 and final['reused_initial'] == 4
    assert saved['execution_transition'] == transition
    assert len(saved['gp_fits']) == 1 and saved['gp_fits'][0]['boundary'] == 4
    np.testing.assert_array_equal(saved['x'][:4], DESIGN)
    np.testing.assert_array_equal(saved['y'][:4], values(DESIGN))
