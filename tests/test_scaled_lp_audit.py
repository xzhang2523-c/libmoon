import pytest
from scripts.audit_scaled_lp_evaluation import match_attempt
from scripts.many_objective_worker import write
from tests.test_many_objective_summary import development, evaluation, P, DIGEST
from scripts.summarize_many_objective import independent_selection, aggregate


def test_auditor_rejects_multiple_terminal_attempts(tmp_path):
    row = dict(status='completed', metrics={'hv':1.})
    for i in range(2):
        folder = tmp_path/f'attempt-{i:03d}'
        folder.mkdir()
        write(folder/'result.json',row)
    with pytest.raises(ValueError,match='duplicate'):
        match_attempt(tmp_path,row)


def test_auditor_rejects_changed_aggregate(tmp_path):
    folder = tmp_path/'attempt-000'
    folder.mkdir()
    write(folder/'result.json',dict(status='completed',metrics={'hv':1.}))
    with pytest.raises(ValueError,match='mismatch'):
        match_attempt(tmp_path,dict(status='completed',metrics={'hv':2.}))


def test_timeout_never_receives_success_subset_mean():
    selection=independent_selection(development(),P,DIGEST)
    rows=evaluation(selection)
    rows[0].update(status='timeout',metrics=None)
    summary=aggregate(rows,P,DIGEST,selection)
    group=summary['groups'][0]
    assert group['failed']==1
    assert group['completed']==9
    assert group['statistics'] is None
    assert not summary['full_comparison_ready']

@pytest.mark.parametrize('tamper', [None, 'protocol_sha256', 'actual_implementation_sha256'])
def test_source_supplement_is_verified_not_blindly_trusted(tmp_path, tamper):
    import copy
    from scripts.audit_scaled_lp_evaluation import audit, sha
    p=copy.deepcopy(P)
    p['methods']=[m for m in p['methods'] if m['id'] in ('epo','pmgda')]
    p['development']['methods']=['epo','pmgda']
    p['development']['expected_runs']=72
    p['evaluation']['expected_slots']=160
    p['execution']={'lp_scaling':True}
    p['reference_fronts']={}
    root=tmp_path/'run';root.mkdir()
    manifest={};actual={}
    for m in p['methods']:
        path=root/'source'/m['implementation'];path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('# current')
        actual[m['id']]=sha(path)
        manifest[str(path.relative_to(root))]=sha(path)
        m['implementation_sha256']='stale'
    write(root/'protocol.json',p)
    manifest['protocol.json']=sha(root/'protocol.json')
    write(root/'manifest.json',manifest)
    supplement=dict(protocol_sha256=sha(root/'protocol.json'),manifest_sha256=sha(root/'manifest.json'),
                    actual_implementation_sha256=actual)
    if tamper:
        supplement[tamper]='wrong'
    write(tmp_path/'supplement.json',supplement)
    if tamper:
        with pytest.raises(ValueError,match='Supplement'):
            audit(root,tmp_path/'supplement.json')
    else:
        result=audit(root,tmp_path/'supplement.json')
        assert len(result['reconciled_metadata'])==2
        assert result['metadata_warnings']==[]
        assert not result['publication_ready']
