import copy
import json
from pathlib import Path

import pytest

from scripts.prepare_formal_evaluation import digest
from scripts.prepare_tabular_evaluation import build_plan, prepare, selections_from_results
from scripts.run_formal_evaluation import execution_lock
from scripts.run_tabular_development import grid


def example():
    cfg=json.loads((Path(__file__).resolve().parents[1]/'docs/evaluation_protocol.json').read_text())['tabular']
    cfg['max_development_epochs']=2
    protocol=dict(config=cfg,jobs=grid(cfg))
    results=[]
    for job in protocol['jobs']:
        identity={k:v for k,v in job.items() if k!='job_id'}
        identity['protocol_digest']=digest(protocol)
        # Identical scores force predeclared earlier-epoch/lower-rate tie breaking.
        records=[dict(identity,epoch=e,split='val',status='completed',selection_hv=.5,mean_bce=.3) for e in [1,2]]
        results.append(dict(identity,validation_records=records))
    return protocol,results


def test_full_grid_selection_produces_twenty_final_trials_and_120_models():
    p,r=example();selections=selections_from_results(p,r);plan=build_plan(p,selections)
    assert plan['planned_trials']==plan['executable_trials']==20
    assert plan['individual_model_trainings']==120 and not plan['test_predictions_executed']
    assert len({j['job_id'] for j in plan['jobs']})==20
    assert all(j['epochs']==1 and j['learning_rate']==.0003 for j in plan['jobs'])
    assert {j['seed'] for j in plan['jobs']}=={100,101,102,103,104}


@pytest.mark.parametrize('damage',['missing_trial','duplicate_trial','wrong_protocol','missing_epoch','test_record'])
def test_partial_or_foreign_evidence_cannot_select(damage):
    p,r=example()
    if damage=='missing_trial':r.pop()
    elif damage=='duplicate_trial':r[-1]=copy.deepcopy(r[0])
    elif damage=='wrong_protocol':r[0]['protocol_digest']='changed'
    elif damage=='missing_epoch':r[0]['validation_records'].pop()
    else:r[0]['validation_records'][0]['split']='test'
    with pytest.raises(ValueError):selections_from_results(p,r)


def test_failed_scheme_kept_in_plan_not_silently_dropped():
    p,r=example()
    for result in r:
        if result['dataset']=='adult' and result['scheme']=='preference_conditioned':
            for row in result['validation_records']:
                row.update(status='algorithm_error',selection_hv=None,mean_bce=None)
    plan=build_plan(p,selections_from_results(p,r))
    assert plan['planned_trials']==20 and plan['executable_trials']==15
    blocked=[j for j in plan['jobs'] if j['status']=='development_failed']
    assert len(blocked)==5 and all(j['learning_rate'] is None and j['epochs'] is None for j in blocked)


def test_live_grid_lock_blocks_preparation_without_output(tmp_path):
    output=tmp_path/'plan.json'
    with execution_lock(tmp_path):
        with pytest.raises(OSError):prepare(tmp_path,output)
    assert not output.exists()


def test_overlap_or_unplanned_checkpoint_rejected():
    p,r=example();selections=selections_from_results(p,r)
    changed=copy.deepcopy(p);changed['config']['evaluation_seeds'][0]=73
    with pytest.raises(ValueError,match='separate'):build_plan(changed,selections)
    selections[0]['epoch']=3
    with pytest.raises(ValueError,match='Unplanned'):build_plan(p,selections)


def test_actual_fixture_training_audits_prepare_and_saved_selection_tamper(
    tmp_path, monkeypatch, retained_evidence_space
):
    from types import SimpleNamespace
    import numpy as np
    import torch
    import scripts.run_tabular_development as runner
    from scripts.benchmark_vlmop1 import write_json
    torch.set_num_threads(1)
    cfg=example()[0]['config']
    cfg.update(device='cpu',batch_size=4,datasets=[{'id':'credit'}],
               schemes=['preference_conditioned'],learning_rates=[.001])
    protocol=dict(config=cfg,jobs=grid(cfg),estimated_storage_bytes=0,source_sha256={})
    train=SimpleNamespace(split='train',x=torch.randn(8,3),y=torch.tensor([0,1]*4),
                          s=torch.tensor([0,0,1,1]*2),row_indices=np.arange(8),feature_names=['a','b','c'])
    val=copy.copy(train);val.split='val';val.row_indices=np.arange(8)+100;val.x=torch.randn(8,3)
    monkeypatch.setattr(runner,'configure_cuda',lambda:None)
    monkeypatch.setattr(runner,'validate',lambda output:protocol)
    monkeypatch.setattr(runner,'check_gpu',lambda output:None)
    monkeypatch.setattr(runner,'load_data',lambda p,n:(train,val))
    original_audit=runner.audit_trial
    def cpu_audit(*args,**kwargs):
        kwargs['device']='cpu'
        return original_audit(*args,**kwargs)
    monkeypatch.setattr(runner,'audit_trial',cpu_audit)
    write_json(tmp_path/'protocol.json',protocol)
    (tmp_path/'source.zip').write_bytes(b'fixture archive identity')
    write_json(tmp_path/'freeze.json',dict(protocol_sha256=runner.sha(tmp_path/'protocol.json'),
                                         source_zip_sha256=runner.sha(tmp_path/'source.zip')))
    retained_evidence_space(tmp_path)
    runner.run(tmp_path)
    prepared=prepare(tmp_path,tmp_path/'plan.json')
    assert prepared['planned_trials']==5 and prepared['executable_trials']==5
    assert len(prepared['development_evidence_sha256'])==8
    stored=runner.read(tmp_path/'selection.json');stored['selections'][0]['epoch']=99
    write_json(tmp_path/'selection.json',stored)
    with pytest.raises(ValueError,match='Saved selection differs'):
        prepare(tmp_path,tmp_path/'must-not-exist.json')
    assert not (tmp_path/'must-not-exist.json').exists()
