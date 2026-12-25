import copy
import pytest
from tests.test_many_objective_summary import P, DIGEST, development, evaluation
from scripts.summarize_many_objective import independent_selection, aggregate
from scripts.merge_many_objective_results import combine, compatible, UPDATED


def reports():
    selection=independent_selection(development(),P,DIGEST)
    old=aggregate(evaluation(selection),P,DIGEST,selection)
    old.update(selection_verified=True,protocol_sha256='old')
    new=copy.deepcopy(old)
    new['slots']=[s for s in new['slots'] if s['method'] in UPDATED]
    new.update(protocol_sha256='new',metadata_warnings=[],evaluation_recorded=160,execution_complete=True)
    return old,new


def test_full_merge_preserves_roster_sources_and_sample_std():
    old,new=reports()
    result=combine(old,new,P)
    assert len(result['groups'])==48 and len(result['slots'])==480
    assert result['table_complete'] and result['all_groups_have_complete_statistics']
    assert sum(s['source']=='original_unaffected' for s in result['slots'])==320
    assert sum(s['source']=='scaled_lp' for s in result['slots'])==160
    assert result['groups'][0]['statistics']['hv']['sample_std']==pytest.approx((55/6)**.5)


@pytest.mark.parametrize('status',['missing','timeout','algorithm_error','not_run_development_failed'])
def test_incomplete_group_never_gets_success_subset_statistics(status):
    old,new=reports();new['slots'][0].update(status=status,metrics=None)
    result=combine(old,new,P)
    group=next(g for g in result['groups'] if g['task']==new['slots'][0]['task'] and g['method']==new['slots'][0]['method'])
    assert group['statistics'] is None
    assert not result['all_groups_have_complete_statistics']
    assert result['table_complete'] is (status!='missing')


@pytest.mark.parametrize('mutation',['duplicate','missing_seed','wrong_seed','old_method','nan','unverified_selection','metadata'])
def test_bad_merge_inputs_rejected(mutation):
    old,new=reports()
    if mutation=='duplicate':new['slots'].append(copy.deepcopy(new['slots'][0]))
    elif mutation=='missing_seed':new['slots'].pop()
    elif mutation=='wrong_seed':new['slots'][0]['seed']=999
    elif mutation=='old_method':new['slots'][0]['method']='mgda'
    elif mutation=='nan':new['slots'][0]['metrics']['hv']=float('nan')
    elif mutation=='unverified_selection':new['selection_verified']=False
    else:new['metadata_warnings']=['unresolved']
    with pytest.raises(ValueError):combine(old,new,P)


def test_old_epo_values_cannot_leak_into_new_missing_slots():
    old,new=reports()
    for s in old['slots']:
        if s['method'] in UPDATED:s['metrics']['hv']=99999.
    for s in new['slots']:s.update(status='missing',metrics=None)
    new.update(selection_verified=False,evaluation_recorded=0,execution_complete=False)
    result=combine(old,new,P)
    assert sum(s['status']=='completed' for s in result['slots'])==320
    assert all(g['statistics'] is None for g in result['groups'] if g['method'] in UPDATED)


@pytest.mark.parametrize('field',['budget','seeds','reference','scaling'])
def test_incompatible_protocol_rejected(field):
    old=copy.deepcopy(P);new=copy.deepcopy(P);new['execution']={'lp_scaling':True}
    if field=='budget':new['budget']['gradient_updates']+=1
    elif field=='seeds':new['evaluation']['seeds'][0]=999
    elif field=='reference':next(iter(new['reference_fronts'].values()))['sha256']='wrong'
    else:new['execution']['lp_scaling']=False
    with pytest.raises(ValueError):compatible(old,new)
