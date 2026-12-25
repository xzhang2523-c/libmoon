import copy

import numpy as np
import pytest

from scripts.tabular_final_statistics import POINT_METRICS,summarize


def fixture():
    config=dict(datasets=[{'id':'adult'}],schemes=['preference_conditioned','independent_fixed_preference_bank'],
                evaluation_seeds=[100,101,102,103,104],preference_first_coordinates=[.05,.5,.95])
    records=[]
    for scheme in config['schemes']:
        for i,seed in enumerate(config['evaluation_seeds']):
            value=.1*i+(.2 if scheme=='preference_conditioned' else .1)
            metrics=dict(split='test',used_for_selection=False,test_hv=value,mean_bce=.5,
                         reports=[{name:.1+j*.1 for name in POINT_METRICS} for j in range(3)])
            records.append(dict(dataset='adult',scheme=scheme,seed=seed,status='completed',test_metrics=metrics))
    return config,records


def test_five_seed_unit_and_pairing_not_fifteen_preference_samples():
    config,records=fixture();report=summarize(records,config,replicates=100)
    hv=report['groups'][0]['quality']['test_hv']
    assert hv['n']==5 and hv['mean']==pytest.approx(.4)
    assert hv['sample_std']==pytest.approx(np.std([.2,.3,.4,.5,.6],ddof=1))
    assert report['groups'][0]['per_preference'][0]['metrics']['bce']['n']==5
    paired=report['paired_contrasts'][0]['quality_difference']['test_hv']
    assert paired['mean_ci95']==pytest.approx([.1,.1])


@pytest.mark.parametrize('damage',['missing','failed'])
def test_incomplete_group_never_reports_success_subset(damage):
    config,records=fixture()
    if damage=='missing':records.pop(0)
    else:records[0].update(status='nonfinite',test_metrics=None)
    report=summarize(records,config,replicates=10)
    assert report['groups'][0]['quality'] is None and report['groups'][0]['per_preference'] is None
    assert report['paired_contrasts'][0]['quality_difference'] is None
    assert report['groups'][1]['quality'] is not None


def test_undefined_metric_not_zero_or_dropped_seed():
    config,records=fixture();records[0]['test_metrics']['test_hv']=None
    records[0]['test_metrics']['reports'][0]['equalized_odds_difference']=None
    report=summarize(records,config,replicates=10)
    assert report['groups'][0]['quality']['test_hv'] is None
    assert report['groups'][0]['per_preference'][0]['metrics']['equalized_odds_difference'] is None
    assert report['groups'][0]['quality']['mean_bce']['n']==5


@pytest.mark.parametrize('damage',['duplicate','wrong_seed','wrong_split','selection','nan'])
def test_foreign_or_invalid_evidence_rejected(damage):
    config,records=fixture()
    if damage=='duplicate':records.append(copy.deepcopy(records[0]))
    elif damage=='wrong_seed':records[0]['seed']=10
    elif damage=='wrong_split':records[0]['test_metrics']['split']='val'
    elif damage=='selection':records[0]['test_metrics']['used_for_selection']=True
    else:records[0]['test_metrics']['test_hv']=float('nan')
    with pytest.raises(ValueError):summarize(records,config,replicates=10)
