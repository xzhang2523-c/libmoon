"""Merge audited unchanged-method results with the complete scaled-LP roster."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.summarize_many_objective import read, sha, require, confined, METRICS, TERMINAL
from scripts.audit_scaled_lp_evaluation import audit

REUSED=('ls','tche','mgda','nsga2')
UPDATED=('epo','pmgda')


def compatible(old,new):
    for k in ('tasks','budget','initialization'):
        require(old[k]==new[k],f'Incompatible {k}')
    for phase, keys in [('development',('tasks','seeds','learning_rates','rule','eligibility','selection_unit')),
                        ('evaluation',('tasks','seeds'))]:
        for k in keys:
            require(old[phase][k]==new[phase][k],f'Incompatible {phase}.{k}')
    require({k:v['sha256'] for k,v in old['reference_fronts'].items()} ==
            {k:v['sha256'] for k,v in new['reference_fronts'].items()},'Reference fronts differ')
    require(new['execution']['lp_scaling'] is True,'Expected scaled LP policy')


def combine(old,new,protocol):
    require(old['selection_verified'],'Old selection not verified')
    require(not new['metadata_warnings'],'Unreconciled new metadata')
    require(new['selection_verified'] or not new['evaluation_recorded'],'New evaluation before selection')
    tasks=protocol['evaluation']['tasks'];seeds=protocol['evaluation']['seeds']
    methods=[m['id'] for m in protocol['methods']]
    require(set(methods)==set(REUSED+UPDATED) and len(methods)==6,'Unexpected method roster')
    require(all(s['method'] in UPDATED for s in new['slots']), 'Old method injected into new report')
    require(all(s['status']=='completed' for s in old['slots'] if s['method'] in REUSED),
            'Reusable old result no longer complete')
    mapping={m:'original_unaffected' if m in REUSED else 'scaled_lp' for m in methods}
    return combine_sources({'original_unaffected':old,'scaled_lp':new},mapping,protocol)


def combine_sources(reports, method_sources, protocol):
    """Select each method's fixed source without looking at its scores."""
    tasks=protocol['evaluation']['tasks'];seeds=protocol['evaluation']['seeds']
    methods=[m['id'] for m in protocol['methods']]
    require(set(methods)==set(REUSED+UPDATED) and len(methods)==6,'Unexpected method roster')
    require(set(method_sources)==set(methods),'Incomplete method/source mapping')
    require(set(method_sources.values())==set(reports),'Unexpected or missing source')
    slots=[]
    for label,report in reports.items():
        selected=[m for m in methods if method_sources[m]==label]
        require(not report.get('metadata_warnings',[]),'Unreconciled source metadata')
        require(report['selection_verified'] or not report.get('evaluation_recorded',0),
                'Source evaluation before selection')
        require(all(s['method'] in methods for s in report['slots']),'Unknown method in report')
        chosen=[s for s in report['slots'] if s['method'] in selected]
        expected={(t,m,s) for t in tasks for m in selected for s in seeds}
        keys=[(s['task'],s['method'],s['seed']) for s in chosen]
        require(len(keys)==len(set(keys)) and set(keys)==expected,'Missing, duplicate or unexpected seed slot')
        for s in chosen:
            require(s['status'] in TERMINAL|{'missing','not_run_development_failed'},'Unknown status')
            if s['status']=='completed':
                require(all(math.isfinite(s['metrics'][m]) for m in METRICS),'Nonfinite metric')
            slots.append(dict(s,source=label,source_protocol_sha256=report['protocol_sha256']))
    groups=[]
    for task in tasks:
        for method in methods:
            rows=[s for s in slots if s['task']==task and s['method']==method]
            counts=Counter(s['status'] for s in rows)
            complete=counts['completed']==len(seeds)
            stats={m:dict(mean=statistics.mean(s['metrics'][m] for s in rows),
                         sample_std=statistics.stdev(s['metrics'][m] for s in rows)) for m in METRICS} if complete else None
            groups.append(dict(task=task,method=method,planned=len(seeds),completed=counts['completed'],
                failed=sum(counts[s] for s in TERMINAL-{'completed'}),missing=counts['missing'],
                blocked=counts['not_run_development_failed'],statuses=dict(counts),statistics=stats,
                source=rows[0]['source'],source_protocol_sha256=rows[0]['source_protocol_sha256']))
    return dict(groups=groups,slots=slots,planned_slots=len(slots),
        table_complete=all(g['missing']==0 for g in groups) and all(r.get('execution_complete',True) for r in reports.values()),
        all_groups_have_complete_statistics=all(g['statistics'] is not None for g in groups),
        method_sources=dict(method_sources),
        timing_comparison=False)


def merge_sources(source_map):
    """Audit the new source and bind archived audits/results to explicit hashes."""
    specification=read(source_map)
    mapping=specification['method_sources']; entries=specification['sources']
    require(set(mapping.values())==set(entries),'Source map contains unused or missing sources')
    comparison=specification['comparison_protocol']
    require(sha(comparison['path'])==comparison['sha256'],'Comparison protocol changed')
    protocol=read(comparison['path'])
    updated=[label for label,entry in entries.items() if entry['role']=='updated']
    require(len(updated)==1,'Exactly one updated queue is required')
    updated_protocol=read(Path(entries[updated[0]]['root'])/'protocol.json')
    reports={};identities={};verified=0;archive_hashes={};proof_hashes={}
    for label,entry in entries.items():
        root=Path(entry['root']).resolve()
        digest=sha(root/'protocol.json')
        require(digest==entry['protocol_sha256'] and sha(root/'manifest.json')==entry['manifest_sha256'],
                'Source identity mismatch')
        p=read(root/'protocol.json')
        compatible(protocol,p if label==updated[0] else updated_protocol)
        compatible(p,updated_protocol)
        for name,expected in read(root/'manifest.json').items():
            require(sha(confined(root,name))==expected,'Source fixed input changed')
        if entry['role']=='updated':
            report=audit(root,entry.get('identity_supplement'))
        else:
            require(entry['role']=='archived','Unknown source role')
            bound=entry['audit']
            require(sha(bound['path'])==bound['sha256'],'Archived audit changed')
            report=read(bound['path'])
            archive_hashes[label]=bound['sha256']
            proof=entry['reuse_proof']
            require(sha(proof['path'])==proof['sha256'],'Reuse proof changed')
            proof_data=read(proof['path'])
            require(proof_data['source_protocol_sha256']==digest and
                    proof_data['target_protocol_sha256']==entries[updated[0]]['protocol_sha256'] and
                    proof_data['source_manifest_sha256']==entry['manifest_sha256'] and
                    proof_data['target_manifest_sha256']==entries[updated[0]]['manifest_sha256'] and
                    set(proof_data['methods'])=={m for m,s in mapping.items() if s==label},
                    'Reuse proof identity or methods mismatch')
            proof_hashes[label]=proof['sha256']
        require(report['protocol_sha256']==digest,'Audit protocol mismatch')
        require(report.get('manifest_sha256')==entry['manifest_sha256'],'Audit manifest mismatch')
        raw_slots={}
        for name,expected in report['result_hashes'].items():
            path=confined(root,name)
            require(sha(path)==expected,'Audited result changed')
            row=read(path)
            if mapping.get(row['method'])!=label:
                continue
            if row['phase']=='evaluation':
                key=(row['task'],row['method'],row['seed'])
                require(key not in raw_slots,'Duplicate raw formal position')
                raw_slots[key]=row
            for artifact,expected_artifact in row['artifacts'].items():
                require(sha(confined(path.parent,artifact))==expected_artifact,'Selected source artifact changed')
                if entry['role']=='archived':
                    verified+=1
        for slot in report['slots']:
            if mapping.get(slot['method'])!=label or slot['status'] not in TERMINAL:
                continue
            key=(slot['task'],slot['method'],slot['seed'])
            require(key in raw_slots,'Audited slot lacks bound raw evidence')
            raw=raw_slots[key]
            require(all(slot.get(k)==raw.get(k) for k in ('status','learning_rate','metrics','error')),
                    'Audited slot differs from bound raw evidence')
        reports[label]=report
        identities[label]=dict(protocol_id=p['protocol_id'],protocol_sha256=digest,
            manifest_sha256=entry['manifest_sha256'],methods=[m for m,s in mapping.items() if s==label],
            source_commit=p.get('execution',{}).get('source_commit'))
    result=combine_sources(reports,mapping,protocol)
    new=reports[updated[0]]
    result['provenance']=dict(new_audit=new,source_audits=reports,updated_source=updated[0],
        source_map_sha256=sha(source_map),archived_audit_sha256=archive_hashes,reuse_proof_sha256=proof_hashes,
        old_artifacts_reverified=verified,old_audit_sha256=None,reuse_receipt_sha256=None,
        identity_supplement_sha256=sha(entries[updated[0]]['identity_supplement']) if entries[updated[0]].get('identity_supplement') else None,
        old_result_hashes={},new_result_hashes=new['result_hashes'],
        source_result_hashes={label:r['result_hashes'] for label,r in reports.items()},merge_script_sha256=sha(__file__))
    return result,protocol,updated_protocol,identities,read(Path(entries[updated[0]]['root'])/'environment.json')


def merge(old_root,new_root,old_audit,reuse_receipt,supplement):
    old_root=old_root.resolve();new_root=new_root.resolve()
    reuse=read(reuse_receipt)
    require(sha(old_audit)==reuse['original_evidence_audit']['report_sha256'],'Old audit receipt mismatch')
    require(sha(old_root/'manifest.json')==reuse['old_manifest_sha256'],'Old source identity mismatch')
    require(sha(new_root/'manifest.json')==reuse['new_manifest_sha256'],'New source identity mismatch')
    old=read(old_audit);op=read(old_root/'protocol.json');np=read(new_root/'protocol.json')
    require(old['protocol_sha256']==sha(old_root/'protocol.json'),'Old protocol changed')
    compatible(op,np)
    for name,digest in read(old_root/'manifest.json').items():
        require(sha(confined(old_root,name))==digest,'Old fixed input changed')
    verified=0
    for name,digest in old['result_hashes'].items():
        path=confined(old_root,name)
        require(sha(path)==digest,'Old result changed since audit')
        row=read(path)
        if row['method'] not in REUSED:
            continue
        for artifact,expected in row['artifacts'].items():
            require(sha(confined(path.parent,artifact))==expected,'Old artifact changed since audit')
            verified+=1
    new=audit(new_root,supplement)
    result=combine(old,new,op)
    result['provenance']=dict(old_root=str(old_root),new_root=str(new_root),
        old_audit_sha256=sha(old_audit),reuse_receipt_sha256=sha(reuse_receipt),
        identity_supplement_sha256=sha(supplement),old_artifacts_reverified=verified,
        old_result_hashes=old['result_hashes'],new_result_hashes=new['result_hashes'],
        new_audit=new,merge_script_sha256=sha(__file__))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('old-root','new-root','old-audit','reuse-receipt','identity-supplement','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    require(not a.output.exists(),'Preserve previous output; choose a fresh directory')
    require(all(not a.output.resolve().is_relative_to(r.resolve()) for r in (a.old_root,a.new_root)),
            'Output must be outside experiment roots')
    result=merge(a.old_root,a.new_root,a.old_audit,a.reuse_receipt,a.identity_supplement)
    a.output.mkdir(parents=True)
    (a.output/'merged.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    with (a.output/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['task','method','source','protocol_sha256','planned','completed','failed','blocked','missing','hv_mean','hv_std','igd_plus_mean','igd_plus_std'])
        for g in result['groups']:
            w.writerow([g['task'],g['method'],g['source'],g['source_protocol_sha256']]+[
                g[k] for k in ('planned','completed','failed','blocked','missing')]+[
                g['statistics'][m][s] if g['statistics'] else '' for m in ('hv','igd_plus') for s in ('mean','sample_std')])
    (a.output/'per-seed.json').write_text(json.dumps(result['slots'],indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(groups=len(result['groups']),slots=len(result['slots']),table_complete=result['table_complete'],
        successful_slots=sum(s['status']=='completed' for s in result['slots']),missing=sum(s['status']=='missing' for s in result['slots']))))


if __name__=='__main__':
    main()
