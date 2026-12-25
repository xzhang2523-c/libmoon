import copy
import json
from pathlib import Path

import pytest

from scripts.report_tabular_budget import estimate,report


def fixture():
    design=json.loads((Path(__file__).resolve().parents[1]/'docs/evaluation_protocol.json').read_text())['tabular']
    records=[dict(dataset=d['id'],scheme=s,epochs=2,model_count=1 if s=='preference_conditioned' else 11,
                  wall_seconds=2.,audit_seconds=4.,
                  storage=dict(total_bytes=55,initial_checkpoint_bytes=10,epoch_bytes={'epoch-001':20,'epoch-002':20}),
                  audit=dict(status='completed_evidence_validated',objective_and_optimizer_trajectory_verified=True))
             for d in design['datasets'] for s in design['schemes']]
    return design,records


def test_bank_already_in_calibration_not_multiplied_eleven_again():
    design,records=fixture();result=estimate(design,records)
    assert result['development_trials']==24 and result['individual_model_trainings']==144
    assert result['estimated_serial_run_seconds']==4800
    assert result['estimated_serial_full_audit_seconds']==9600
    assert result['estimated_serial_total_seconds']==14400
    assert result['estimated_storage_bytes']==24*(10+5+200*20)


@pytest.mark.parametrize('damage',['missing','duplicate','failed_audit','no_replay','nan','bank_count','storage','overlap'])
def test_incomplete_or_invalid_calibration_rejected(damage):
    design,records=fixture()
    if damage=='missing':records.pop()
    elif damage=='duplicate':records.append(copy.deepcopy(records[0]))
    elif damage=='failed_audit':records[0]['audit']['status']='partial_evidence_validated'
    elif damage=='no_replay':records[0]['audit']['objective_and_optimizer_trajectory_verified']=False
    elif damage=='nan':records[0]['wall_seconds']=float('nan')
    elif damage=='bank_count':records[1]['model_count']=1
    elif damage=='storage':records[0]['storage']['total_bytes']=1
    else:design['development_seeds']=[100,11]
    with pytest.raises(ValueError):estimate(design,records)


def test_missing_real_calibration_never_writes_estimate(tmp_path):
    output=tmp_path/'budget.json'
    with pytest.raises(ValueError,match='not completed'):report(tmp_path/'missing',output)
    assert not output.exists()


@pytest.mark.parametrize('damage',[None,'design','artifact'])
def test_report_binds_calibration_inventory_and_design(tmp_path,damage):
    import hashlib
    design,records=fixture();calibration=tmp_path/'calibration';calibration.mkdir()
    design_path=Path(__file__).resolve().parents[1]/'docs/evaluation_protocol.json'
    source_hash=hashlib.sha256(design_path.read_bytes()).hexdigest()
    (calibration/'protocol.json').write_text(json.dumps(dict(source_sha256={'docs/evaluation_protocol.json':source_hash if damage!='design' else '0'*64})))
    (calibration/'summary.json').write_text(json.dumps(dict(status='calibration_completed',results=records)))
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in calibration.iterdir()}
    (calibration/'manifest-sha256.json').write_text(json.dumps(manifest))
    if damage=='artifact':(calibration/'summary.json').write_text(json.dumps(dict(status='calibration_completed',results=[])))
    output=tmp_path/'budget.json'
    if damage:
        with pytest.raises(ValueError):report(calibration,output)
        assert not output.exists()
    else:
        assert report(calibration,output)['development_trials']==24
        assert output.exists()
