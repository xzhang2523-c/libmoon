"""Audit and export a completed comparison as a portable five-file result bundle."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.merge_many_objective_results import merge, merge_sources, REUSED, UPDATED
from scripts.summarize_many_objective import METRICS, TERMINAL, read, require, sha

DISPLAY = dict(ls='LS', tche='Tche', mgda='MGDA', epo='EPO', pmgda='PMGDA', nsga2='NSGA-II')


def serialize(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'


def validate_complete(result, protocol, identities):
    """Recheck exported roster/counts/statistics against every per-seed outcome."""
    audit = result['provenance']['new_audit']
    require(result['table_complete'] and audit['execution_complete'], 'Evaluation has not finished')
    require(audit['selection_verified'] and not audit['metadata_warnings'], 'Unverified selection or source identity')
    tasks, seeds = protocol['evaluation']['tasks'], protocol['evaluation']['seeds']
    methods = [m['id'] for m in protocol['methods']]
    require(len(tasks) == 8 and len(seeds) == 10 and len(methods) == 6, 'Expected eight tasks, six methods and ten seeds')
    require(set(methods) == set(REUSED + UPDATED), 'Unexpected method roster')
    expected = set(itertools.product(tasks, methods, seeds))
    slots = result['slots']
    keys = [(s['task'], s['method'], s['seed']) for s in slots]
    require(len(keys) == len(set(keys)) == len(expected) and set(keys) == expected, 'Missing or duplicate formal positions')
    require(result['planned_slots'] == len(expected), 'Incorrect planned-slot count')
    mapping=result.get('method_sources') or {m:'original_unaffected' if m in REUSED else 'scaled_lp' for m in methods}
    require(set(mapping)==set(methods),'Incomplete method/source mapping')
    expected_sources = {source:sum(s==source for s in mapping.values())*len(tasks)*len(seeds)
                        for source in set(mapping.values())}
    require(Counter(s['source'] for s in slots) == expected_sources, 'Incorrect source roster')
    updated=result['provenance'].get('updated_source','scaled_lp')
    blocked = sum(s['status'] == 'not_run_development_failed' and s['source'] == updated for s in slots)
    require(audit['calibration_recorded'] == audit.get('calibration_planned',4) and
            audit['development_recorded'] == audit.get('development_planned',72) and
            audit['evaluation_recorded'] + blocked == expected_sources[updated],
            'Incomplete or inconsistent audited phase counts')
    for s in slots:
        source = mapping[s['method']]
        require(s['source'] == source, 'Wrong method provenance')
        require(s['source_protocol_sha256'] == identities[source]['protocol_sha256'], 'Wrong source protocol')
        require(s['status'] in TERMINAL | {'not_run_development_failed'}, 'Nonterminal formal position')
        if s['method'] in REUSED:
            require(s['status'] == 'completed', 'Archived reuse contains a failed result')
        if s['status'] == 'completed':
            require(all(math.isfinite(s['metrics'][m]) for m in METRICS), 'Nonfinite metric')
    groups = result['groups']
    group_keys = [(g['task'], g['method']) for g in groups]
    require(len(group_keys) == len(set(group_keys)) == 48 and set(group_keys) == set(itertools.product(tasks, methods)),
            'Missing or duplicate groups')
    for g in groups:
        rows = [s for s in slots if (s['task'], s['method']) == (g['task'], g['method'])]
        counts = Counter(s['status'] for s in rows)
        require((g['planned'], g['completed'], g['failed'], g['blocked'], g['missing']) ==
                (10, counts['completed'], sum(counts[s] for s in TERMINAL - {'completed'}),
                 counts['not_run_development_failed'], 0), 'Group counts disagree with seed outcomes')
        if counts['completed'] != 10:
            require(g['statistics'] is None, 'Incomplete group has successful-subset statistics')
        else:
            require(g['statistics'] is not None, 'Complete group lacks statistics')
            for metric in METRICS:
                values = [s['metrics'][metric] for s in rows]
                for label, value in [('mean', statistics.mean(values)), ('sample_std', statistics.stdev(values))]:
                    require(math.isclose(g['statistics'][metric][label], value, rel_tol=1e-12, abs_tol=1e-12),
                            'Group statistics disagree with seed outcomes')
        require(g['source'] == rows[0]['source'] and g['source_protocol_sha256'] == rows[0]['source_protocol_sha256'],
                'Group provenance disagrees with seed outcomes')
    require(result['all_groups_have_complete_statistics'] == all(g['statistics'] is not None for g in groups),
            'Incorrect complete-statistics flag')


def markdown(value):
    return str(value).replace('|', '\\|').replace('\r', ' ').replace('\n', ' ')


def build_documents(result, old_protocol, new_protocol, identities, runtime):
    validate_complete(result, old_protocol, identities)
    groups, slots = result['groups'], result['slots']
    counts = Counter(s['status'] for s in slots)
    failed = sum(counts[s] for s in TERMINAL - {'completed'})
    blocked = counts['not_run_development_failed']
    complete_groups = sum(g['statistics'] is not None for g in groups)
    audit = result['provenance']['new_audit']
    config = dict(schema_version=1, scope='Configuration of an audited completed comparison, not an execution protocol.',
        tasks=new_protocol['tasks'], budget=new_protocol['budget'],
        development={k: new_protocol['development'][k] for k in
                     ('tasks', 'seeds', 'learning_rates', 'rule', 'eligibility', 'selection_unit')},
        evaluation_seeds=new_protocol['evaluation']['seeds'], sources=identities,
        runtime={k: runtime[k] for k in ('python', 'torch', 'cuda', 'gpu') if k in runtime},
        lp_scaling=True, timing_comparison=False)
    csv_text = io.StringIO(newline='')
    writer = csv.writer(csv_text, lineterminator='\n')
    writer.writerow(['task', 'method', 'source', 'protocol_sha256', 'planned', 'completed', 'failed', 'blocked',
                     'missing', 'hv_mean', 'hv_std', 'igd_plus_mean', 'igd_plus_std'])
    for g in groups:
        writer.writerow([g[k] for k in ('task', 'method', 'source', 'source_protocol_sha256', 'planned',
                                        'completed', 'failed', 'blocked', 'missing')] +
                        [g['statistics'][m][s] if g['statistics'] is not None else ''
                         for m in ('hv', 'igd_plus') for s in ('mean', 'sample_std')])
    lines = ['# DTLZ multi-objective benchmark results', '',
        f'This completed comparison contains 48 groups and 480 formal seed positions: {counts["completed"]} successful, '
        f'{failed} failed, {blocked} blocked by development selection, and zero missing. '
        f'{complete_groups} groups have complete ten-seed statistics.', '',
        '[Comparison CSV](comparison.csv) · [Per-seed outcomes](per-seed.json) · '
        '[Configuration](evaluation-config.json) · [Audit receipt](audit-receipt.json)', '',
        '## Versions and evidence', '',
        'Each method uses its explicitly assigned source. Development selection and formal '
        'outcomes retain their audited identities; every seed keeps its source protocol hash.', '',
        'Raw results and historical failures remain unchanged. A failed or blocked group retains all ten '
        'positions and has blank means and standard deviations; its successful subset is not averaged.', '',
        '## Complete comparison', '',
        '| Task | Method | Successful/planned | HV (higher is better) | IGD+ (lower is better) |',
        '|---|---|---:|---:|---:|']
    for g in groups:
        values = ([f'{g["statistics"][m]["mean"]:.6g} ± {g["statistics"][m]["sample_std"]:.3g}'
                   for m in ('hv', 'igd_plus')] if g['statistics'] is not None else ['—', '—'])
        lines.append(f'| {g["task"]} | {DISPLAY[g["method"]]} | {g["completed"]}/{g["planned"]} | {values[0]} | {values[1]} |')
    lines += ['', 'Values are means and sample standard deviations across all ten seeds. '
              'Compare HV and IGD+ within the same task. Shared-device timings are diagnostic, not an exclusive-device speed ranking.', '',
              '## Non-successful positions', '', '| Task | Method | Seed | Status | Error |', '|---|---|---:|---|---|']
    for s in slots:
        if s['status'] != 'completed':
            lines.append(f'| {s["task"]} | {DISPLAY[s["method"]]} | {s["seed"]} | {s["status"]} | {markdown(s.get("error", ""))} |')
    if not failed and not blocked:
        lines += ['', 'All 480 formal positions completed successfully.']
    lines += ['', '## Audit scope', '',
        'The new queue audit checks source identity, development selection, final-job binding, saved trajectory '
        'objectives, endpoint metrics and cost events. The archived audit and reuse receipt bind the old results; '
        'their result hashes and reused-method artifacts were rechecked. Old trajectories were not fully recomputed '
        'and individual LP/QP solves were not replayed during this export. Timeout records have identity-only audit scope.', '',
        'The portable bundle contains derived tables and provenance. Independent raw-result re-auditing requires '
        'all assigned run archives and their bound receipts.', '']
    # Spell out the actual source assignment rather than assuming a pair.
    assignments=result['method_sources']
    lines += ['## Source assignment', '', '| Source | Methods | Formal positions | Protocol SHA-256 |',
              '|---|---|---:|---|']
    for label,identity in identities.items():
        selected=[m for m,s in assignments.items() if s==label]
        lines.append(f'| {markdown(label)} | {", ".join(DISPLAY[m] for m in selected)} | '
                     f'{sum(s["source"]==label for s in slots)} | `{identity["protocol_sha256"]}` |')
    lines.append('')
    documents = {'README.md': '\n'.join(lines), 'comparison.csv': csv_text.getvalue(),
                 'per-seed.json': serialize(slots), 'evaluation-config.json': serialize(config)}
    provenance = result['provenance']
    receipt = dict(schema_version=1, exported_at=datetime.now(timezone.utc).isoformat(),
        groups=48, planned_slots=480, successful_slots=counts['completed'], failed_slots=failed,
        algorithm_failures=counts['algorithm_error'], timeout_slots=counts['timeout'], blocked_slots=blocked,
        missing_slots=0, complete_statistics_groups=complete_groups, table_complete=True,
        all_groups_have_complete_statistics=result['all_groups_have_complete_statistics'], timing_comparison=False,
        sources=identities, selection_verified=audit['selection_verified'], execution_complete=audit['execution_complete'],
        calibration_records=audit['calibration_recorded'], development_records=audit['development_recorded'],
        evaluation_records=audit['evaluation_recorded'], metadata_warnings=audit['metadata_warnings'],
        new_artifact_hashes_verified=audit['artifact_hashes_verified'], old_artifact_hashes_reverified=provenance['old_artifacts_reverified'],
        old_audit_sha256=provenance['old_audit_sha256'], reuse_receipt_sha256=provenance['reuse_receipt_sha256'],
        identity_receipt_sha256=provenance['identity_supplement_sha256'],
        merge_script_sha256=provenance['merge_script_sha256'], audit_script_sha256=audit['audit_script_sha256'],
        exporter_script_sha256=sha(__file__),
        raw_result_hashes=provenance.get('source_result_hashes',
            dict(original_unaffected=provenance['old_result_hashes'], scaled_lp=provenance['new_result_hashes'])),
        audit_scope=audit['scope'],
        files_sha256={n: hashlib.sha256(content.encode('utf-8')).hexdigest() for n, content in documents.items()})
    for name in ('source_map_sha256','archived_audit_sha256','reuse_proof_sha256'):
        if name in provenance:receipt[name]=provenance[name]
    documents['audit-receipt.json'] = serialize(receipt)
    # An exported bundle must not publish local machine paths from an error or row.
    require(not any(re.search(r'(?<!\w)[A-Za-z]:[\\/]|(?:^|[\s"(])/(?:Users|home|tmp|mnt)/', text)
                    for text in documents.values()),
            'Portable export contains a local absolute path')
    return documents, receipt


def export(old_root, new_root, old_audit, reuse_receipt, identity_receipt, output):
    old_root, new_root, output = [Path(p).resolve() for p in (old_root, new_root, output)]
    require(not output.exists(), 'Preserve prior output; use a fresh directory')
    require(not any(output.is_relative_to(root) for root in (old_root, new_root)), 'Output must be outside experiment roots')
    # All independent input/result checks run before an output directory exists.
    result = merge(old_root, new_root, Path(old_audit), Path(reuse_receipt), Path(identity_receipt))
    identities = {}
    for source, root in [('original_unaffected', old_root), ('scaled_lp', new_root)]:
        protocol = read(root / 'protocol.json')
        identities[source] = dict(protocol_id=protocol['protocol_id'], protocol_sha256=sha(root / 'protocol.json'),
                                  manifest_sha256=sha(root / 'manifest.json'))
        if 'source_commit' in protocol.get('execution', {}):
            identities[source]['source_commit'] = protocol['execution']['source_commit']
    documents, receipt = build_documents(result, read(old_root / 'protocol.json'), read(new_root / 'protocol.json'),
                                         identities, read(new_root / 'environment.json'))
    output.mkdir(parents=True)
    for name, content in documents.items():
        (output / name).write_bytes(content.encode('utf-8'))
    return receipt


def export_sources(source_map, output):
    output=Path(output).resolve()
    require(not output.exists(),'Preserve prior output; use a fresh directory')
    specification=read(source_map)
    require(all(not output.is_relative_to(Path(s['root']).resolve()) for s in specification['sources'].values()),
            'Output must be outside experiment roots')
    result,old_protocol,new_protocol,identities,runtime=merge_sources(source_map)
    documents,receipt=build_documents(result,old_protocol,new_protocol,identities,runtime)
    output.mkdir(parents=True)
    for name,content in documents.items():(output/name).write_bytes(content.encode('utf-8'))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source-map',type=Path)
    for name in ('old-root', 'new-root', 'old-audit', 'reuse-receipt', 'identity-supplement'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    if args.source_map:
        require(all(v is None for v in (args.old_root,args.new_root,args.old_audit,args.reuse_receipt,args.identity_supplement)),
                'Do not mix source-map and legacy source arguments')
        receipt=export_sources(args.source_map,args.output)
    else:
        require(all(v is not None for v in (args.old_root,args.new_root,args.old_audit,args.reuse_receipt,args.identity_supplement)),
                'Supply all legacy sources or one explicit source map')
        receipt = export(args.old_root, args.new_root, args.old_audit, args.reuse_receipt, args.identity_supplement, args.output)
    print(json.dumps(dict(output=str(args.output.resolve()), groups=receipt['groups'], slots=receipt['planned_slots'],
                          successes=receipt['successful_slots'], failures=receipt['failed_slots'], blocked=receipt['blocked_slots'])))


if __name__ == '__main__':
    main()
