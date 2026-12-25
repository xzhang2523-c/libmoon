import copy
import numpy as np
import pytest
from scripts.formal_statistics import interval,summarize
from scripts.report_formal_evaluation import generate
from scripts.benchmark_vlmop1 import write_json


def fixture():
    # Large across-seed shifts but constant paired differences.
    return [dict(task='task',method=method,seed=seed,status='completed',
                 metrics=dict(hv=value+(1 if method=='tche' else 0),
                              igd_plus=value-(1 if method=='tche' else 0)))
            for method in ['ls','tche'] for seed,value in [(100,2),(101,102)]]


def report(records):return summarize(records,['task'],['ls','tche'],[100,101])


def test_bootstrap_sample_std_and_known_endpoints():
    actual=interval([1,3])
    assert actual['mean']==2 and actual['sample_std']==pytest.approx(np.sqrt(2))
    assert actual['mean_ci95']==[1.,3.]
    assert interval([5]*10)==dict(n=10,mean=5.,sample_std=0.,mean_ci95=[5.,5.])
    assert interval([1,3])==actual


def test_seed_paired_resampling_preserves_constant_difference():
    actual=report(fixture())
    pair=actual['contrasts'][0]['quality_difference']
    assert pair['hv']['mean_ci95']==[1.,1.]
    assert pair['igd_plus']['mean_ci95']==[-1.,-1.]
    assert pair['hv']['sample_std']==0
    assert actual==report(list(reversed(fixture())))


@pytest.mark.parametrize('damage',['missing','failed'])
def test_incomplete_group_is_null_not_success_subset_mean(damage):
    records=fixture()
    if damage=='missing':records.pop()
    else:records[-1]=dict(records[-1],status='algorithm_error')
    result=report(records)
    affected=next(g for g in result['groups'] if g['method']=='tche')
    assert affected['quality'] is None and affected['completion_rate']==.5
    assert affected['missing_seeds']==([101] if damage=='missing' else [])
    assert affected['failed_seeds']==([101] if damage=='failed' else [])
    assert result['contrasts'][0]['quality_difference'] is None
    assert result['contrasts'][0]['available_pair_seeds']==[100]
    assert result['groups'][0]['quality'] is not None


@pytest.mark.parametrize('damage',['duplicate','foreign_seed','nan','negative','unknown_status'])
def test_invalid_records_rejected(damage):
    records=copy.deepcopy(fixture())
    if damage=='duplicate':records.append(records[0])
    elif damage=='foreign_seed':records[0]['seed']=10
    elif damage=='nan':records[0]['metrics']['hv']=float('nan')
    elif damage=='negative':records[0]['metrics']['igd_plus']=-1
    else:records[0]['status']='unknown'
    with pytest.raises(ValueError):report(records)


def test_missing_all_records_does_not_become_failure_or_zero_score():
    result=report([])
    assert result['recorded']==0
    for group in result['groups']:
        assert group['quality'] is None and group['failed_seeds']==[]
        assert group['missing_seeds']==[100,101]


def test_incomplete_report_gate_creates_no_output(tmp_path):
    source=tmp_path/'input'
    write_json(source/'protocol.json',dict(plan=dict(jobs=[dict(job_id='missing',status='planned_not_executed')])))
    output=tmp_path/'output'
    with pytest.raises(ValueError,match='no statistical table'):
        generate(source,output)
    assert not output.exists()
