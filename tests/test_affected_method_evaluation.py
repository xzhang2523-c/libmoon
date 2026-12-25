"""Affected plans and fixed three-source comparisons; synthetic evidence only."""
import copy
from collections import Counter
import json
from pathlib import Path

import pytest

from scripts.scaled_lp_plan import calibration_jobs, plan_counts
from scripts.merge_many_objective_results import combine_sources, merge_sources
from scripts.export_many_objective_results import build_documents
from scripts.summarize_many_objective import sha
from tests.test_many_objective_summary import P
from tests.test_merge_many_objective_results import reports


def scoped(methods):
    p=copy.deepcopy(P)
    p['methods']=[copy.deepcopy(next(m for m in P['methods'] if m['id']==name)) for name in methods]
    p['development']['methods']=list(methods)
    p['development']['expected_runs']=36*len(methods)
    p['evaluation']['expected_slots']=80*len(methods)
    p['execution']={'lp_scaling':True}
    return p


@pytest.mark.parametrize('methods,counts',[(('epo','pmgda'),(4,72,160)),(('pmgda',),(2,36,80))])
def test_plan_counts_and_calibration_follow_methods(methods,counts):
    p=scoped(methods)
    assert tuple(plan_counts(p).values())==counts
    assert {j[1] for j in calibration_jobs(p)}==set(methods)
    p['calibration']=dict(jobs=calibration_jobs(p),gradient_updates=20,expected_runs=counts[0])
    assert tuple(plan_counts(p).values())==counts


@pytest.mark.parametrize('mutation',['duplicate','unknown','empty','count','calibration'])
def test_invalid_scoped_plan_is_rejected(mutation):
    p=scoped(('pmgda',))
    if mutation=='duplicate':p['methods']*=2
    elif mutation=='unknown':p['methods'][0]['id']='other'
    elif mutation=='empty':p['methods']=[]
    elif mutation=='count':p['evaluation']['expected_slots']=160
    else:p['calibration']=dict(jobs=[('dtlz2-m3','epo',.003,900)],gradient_updates=20,expected_runs=1)
    with pytest.raises(ValueError):plan_counts(p)


def three_reports():
    old,new=reports()
    epo=copy.deepcopy(new)
    pmgda=copy.deepcopy(new)
    epo['protocol_sha256']='archived-epo'
    epo['slots']=[s for s in epo['slots'] if s['method']=='epo']
    pmgda['protocol_sha256']='updated-pmgda'
    pmgda['slots']=[s for s in pmgda['slots'] if s['method']=='pmgda']
    pmgda.update(calibration_recorded=2,calibration_planned=2,development_recorded=36,
        development_planned=36,evaluation_recorded=80,evaluation_planned=80,
        artifact_hashes_verified=0,audit_script_sha256='test',scope='synthetic only')
    mapping={m['id']:('archived_epo' if m['id']=='epo' else
        'updated_pmgda' if m['id']=='pmgda' else 'original_unaffected') for m in P['methods']}
    return {'original_unaffected':old,'archived_epo':epo,'updated_pmgda':pmgda},mapping


def test_three_sources_ignore_better_unassigned_epo_scores():
    data,mapping=three_reports()
    for slot in data['original_unaffected']['slots']:
        if slot['method']=='epo':slot['metrics']['hv']=1e9
    result=combine_sources(data,mapping,P)
    assert Counter(s['source'] for s in result['slots'])==dict(original_unaffected=320,archived_epo=80,updated_pmgda=80)
    assert max(s['metrics']['hv'] for s in result['slots'] if s['method']=='epo')==9.
    assert len(result['slots'])==480 and result['table_complete']


@pytest.mark.parametrize('mutation',['missing','duplicate','source','failure'])
def test_three_source_positions_and_failures(mutation):
    data,mapping=three_reports()
    if mutation=='missing':data['updated_pmgda']['slots'].pop()
    elif mutation=='duplicate':data['updated_pmgda']['slots'].append(copy.deepcopy(data['updated_pmgda']['slots'][0]))
    elif mutation=='source':mapping.pop('epo')
    else:data['updated_pmgda']['slots'][0].update(status='algorithm_error',metrics=None,error='saved failure')
    if mutation!='failure':
        with pytest.raises(ValueError):combine_sources(data,mapping,P)
        return
    result=combine_sources(data,mapping,P)
    assert result['planned_slots']==480 and result['table_complete']
    assert sum(g['statistics'] is not None for g in result['groups'])==47


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def bound_sources(tmp_path,monkeypatch):
    from scripts import merge_many_objective_results as merger
    data,mapping=three_reports()
    spec=dict(comparison_protocol={},method_sources=mapping,sources={})
    for label,report in data.items():
        root=tmp_path/label
        protocol=copy.deepcopy(P) if label=='original_unaffected' else scoped(('epo','pmgda') if label=='archived_epo' else ('pmgda',))
        protocol['execution']={'lp_scaling':True}
        write(root/'protocol.json',protocol)
        write(root/'manifest.json',{'protocol.json':sha(root/'protocol.json')})
        report.update(protocol_sha256=sha(root/'protocol.json'),manifest_sha256=sha(root/'manifest.json'),result_hashes={})
        write(root/'payload.json',dict(source=label))
        for i,slot in enumerate(report['slots']):
            path=root/f'evaluation-{i}.json'
            row=dict(slot,phase='evaluation',protocol_sha256=report['protocol_sha256'],
                artifacts={'payload.json':sha(root/'payload.json')})
            write(path,row)
            report['result_hashes'][path.name]=sha(path)
        entry=dict(root=str(root),role='updated' if label=='updated_pmgda' else 'archived',
            protocol_sha256=report['protocol_sha256'],manifest_sha256=report['manifest_sha256'])
        if label!='updated_pmgda':
            path=tmp_path/(label+'-audit.json');write(path,report)
            entry['audit']=dict(path=str(path),sha256=sha(path))
        else:
            report['artifact_hashes_verified']=80
            write(root/'environment.json',dict(torch='synthetic'))
        spec['sources'][label]=entry
    target=spec['sources']['updated_pmgda']
    for label,entry in spec['sources'].items():
        if entry['role']=='updated':continue
        path=tmp_path/(label+'-proof.json')
        write(path,dict(source_protocol_sha256=entry['protocol_sha256'],target_protocol_sha256=target['protocol_sha256'],
            source_manifest_sha256=entry['manifest_sha256'],target_manifest_sha256=target['manifest_sha256'],
            methods=[m for m,s in mapping.items() if s==label],basis='Synthetic test, not a scientific reuse proof'))
        entry['reuse_proof']=dict(path=str(path),sha256=sha(path))
    origin=spec['sources']['original_unaffected']
    spec['comparison_protocol']=dict(path=str(tmp_path/'original_unaffected/protocol.json'),sha256=origin['protocol_sha256'])
    monkeypatch.setattr(merger,'audit',lambda *a,**k:data['updated_pmgda'])
    path=tmp_path/'source-map.json';write(path,spec)
    return path,spec,data


def test_bound_three_source_merge_and_portable_export(tmp_path,monkeypatch):
    path,spec,data=bound_sources(tmp_path,monkeypatch)
    result,old,new,identities,runtime=merge_sources(path)
    documents,receipt=build_documents(result,old,new,identities,runtime)
    assert receipt['planned_slots']==480 and receipt['successful_slots']==480
    assert receipt['calibration_records']==2 and receipt['development_records']==36 and receipt['evaluation_records']==80
    assert receipt['old_artifact_hashes_reverified']==400
    assert receipt['new_artifact_hashes_verified']==80
    assert set(receipt['raw_result_hashes'])==set(spec['sources'])
    assert len(json.loads(documents['per-seed.json']))==480
    assert 'archived_epo' in documents['README.md']


@pytest.mark.parametrize('mutation',['protocol','proof','raw','artifact','budget','initialization','reference'])
def test_bound_source_tampering_is_rejected(tmp_path,monkeypatch,mutation):
    path,spec,data=bound_sources(tmp_path,monkeypatch)
    entry=spec['sources']['archived_epo']
    if mutation=='protocol':entry['protocol_sha256']='wrong'
    elif mutation=='proof':entry['reuse_proof']['sha256']='wrong'
    elif mutation=='raw':
        raw=Path(entry['root'])/'evaluation-0.json'
        value=json.loads(raw.read_text());value['metrics']['hv']=999.;write(raw,value)
    elif mutation=='artifact':write(Path(entry['root'])/'payload.json',dict(source='tampered'))
    else:
        protocol_path=Path(entry['root'])/'protocol.json';p=json.loads(protocol_path.read_text())
        if mutation=='budget':p['budget']['gradient_updates']+=1
        elif mutation=='initialization':p['initialization']['dtype']='float32'
        else:next(iter(p['reference_fronts'].values()))['sha256']='wrong'
        write(protocol_path,p);entry['protocol_sha256']=sha(protocol_path)
    write(path,spec)
    with pytest.raises(ValueError):merge_sources(path)
