"""Portable result export must preserve failures and reject unfinished evidence."""
import copy
import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from scripts import export_many_objective_results as exporter
from scripts.merge_many_objective_results import combine
from tests.test_merge_many_objective_results import reports
from tests.test_many_objective_summary import P


def inputs(status=None):
    old, new = reports()
    if status:
        new['slots'][0].update(status=status, metrics=None, error='saved solver failure')
    new.update(selection_verified=True, calibration_recorded=4, development_recorded=72,
               evaluation_recorded=159 if status == 'not_run_development_failed' else 160,
               artifact_hashes_verified=1, audit_script_sha256='a' * 64, scope='test only')
    result = combine(old, new, P)
    result['provenance'] = dict(new_audit=new, old_artifacts_reverified=1, old_audit_sha256='b' * 64,
        reuse_receipt_sha256='c' * 64, identity_supplement_sha256='d' * 64, merge_script_sha256='e' * 64,
        old_result_hashes={}, new_result_hashes={})
    protocol = copy.deepcopy(P)
    identities = {source: dict(protocol_sha256=digest) for source, digest in
                  [('original_unaffected', 'old'), ('scaled_lp', 'new')]}
    return result, protocol, identities


def build(result, protocol, identities):
    return exporter.build_documents(result, protocol, protocol, identities, dict(torch='test'))


def test_complete_bundle_has_all_seeds_zero_metrics_and_sample_std():
    result, protocol, identities = inputs()
    documents, receipt = build(result, protocol, identities)
    rows = list(csv.DictReader(io.StringIO(documents['comparison.csv'])))
    assert len(rows) == 48 and len(json.loads(documents['per-seed.json'])) == 480
    assert float(rows[0]['hv_mean']) == 4.5
    assert float(rows[0]['hv_std']) == pytest.approx((55 / 6) ** .5)
    assert json.loads(documents['per-seed.json'])[0]['metrics']['hv'] == 0
    assert receipt['successful_slots'] == 480 and receipt['complete_statistics_groups'] == 48
    for name, expected in receipt['files_sha256'].items():
        assert hashlib.sha256(documents[name].encode()).hexdigest() == expected


@pytest.mark.parametrize('status', ['algorithm_error', 'timeout', 'not_run_development_failed'])
def test_non_success_keeps_seed_and_blanks_whole_group(status):
    result, protocol, identities = inputs(status)
    documents, receipt = build(result, protocol, identities)
    failed = next(s for s in json.loads(documents['per-seed.json']) if s['status'] == status)
    row = next(r for r in csv.DictReader(io.StringIO(documents['comparison.csv']))
               if (r['task'], r['method']) == (failed['task'], failed['method']))
    assert row['completed'] == '9' and row['hv_mean'] == row['igd_plus_mean'] == ''
    assert failed['seed'] == 410 and failed['error'] == 'saved solver failure'
    assert receipt['successful_slots'] == 479 and receipt['complete_statistics_groups'] == 47
    assert not receipt['all_groups_have_complete_statistics']


@pytest.mark.parametrize('mutation', ['unfinished', 'selection', 'metadata', 'duplicate', 'missing', 'source',
                                    'digest', 'statistics', 'counts', 'group_duplicate', 'flag', 'nan', 'phase_count'])
def test_invalid_export_evidence_is_rejected(mutation):
    result, protocol, identities = inputs()
    audit = result['provenance']['new_audit']
    if mutation == 'unfinished': audit['execution_complete'] = False
    elif mutation == 'selection': audit['selection_verified'] = False
    elif mutation == 'metadata': audit['metadata_warnings'] = ['stale source hash']
    elif mutation == 'duplicate': result['slots'][-1] = copy.deepcopy(result['slots'][0])
    elif mutation == 'missing': result['slots'][0]['status'] = 'missing'
    elif mutation == 'source': result['slots'][0]['source'] = 'scaled_lp'
    elif mutation == 'digest': result['slots'][0]['source_protocol_sha256'] = 'wrong'
    elif mutation == 'statistics': result['groups'][0]['statistics']['hv']['mean'] = 999
    elif mutation == 'counts': result['groups'][0]['completed'] = 9
    elif mutation == 'group_duplicate': result['groups'][-1] = copy.deepcopy(result['groups'][0])
    elif mutation == 'flag': result['all_groups_have_complete_statistics'] = False
    elif mutation == 'phase_count': audit['evaluation_recorded'] -= 1
    else: result['slots'][0]['metrics']['hv'] = float('nan')
    with pytest.raises(ValueError):
        build(result, protocol, identities)


def test_successful_subset_statistics_cannot_be_exported():
    result, protocol, identities = inputs('algorithm_error')
    group = next(g for g in result['groups'] if g['statistics'] is None)
    group['statistics'] = copy.deepcopy(result['groups'][0]['statistics'])
    with pytest.raises(ValueError, match='successful-subset'):
        build(result, protocol, identities)


def test_local_path_in_failure_rejects_portable_export():
    result, protocol, identities = inputs('algorithm_error')
    next(s for s in result['slots'] if s['status'] == 'algorithm_error')['error'] = r'C:\Users\private\result.json'
    with pytest.raises(ValueError, match='absolute path'):
        build(result, protocol, identities)


def test_public_url_in_error_is_preserved():
    result, protocol, identities = inputs('algorithm_error')
    next(s for s in result['slots'] if s['status'] == 'algorithm_error')['error'] = 'See https://example.org/reference'
    documents, _ = build(result, protocol, identities)
    assert 'https://example.org/reference' in documents['README.md']


def test_completed_export_is_reproducible_except_timestamp():
    result, protocol, identities = inputs('algorithm_error')
    first, _ = build(result, protocol, identities)
    second, _ = build(result, protocol, identities)
    for name in ('README.md', 'comparison.csv', 'per-seed.json', 'evaluation-config.json'):
        assert first[name] == second[name]


def test_export_cannot_overwrite_existing_output(tmp_path):
    output = tmp_path / 'existing'
    output.mkdir()
    (output / 'keep').write_text('unchanged')
    with pytest.raises(ValueError, match='fresh directory'):
        exporter.export(tmp_path / 'old', tmp_path / 'new', Path('unused'), Path('unused'), Path('unused'), output)
    assert (output / 'keep').read_text() == 'unchanged'


def test_export_cannot_write_inside_raw_run(tmp_path):
    old, new = tmp_path / 'old', tmp_path / 'new'
    with pytest.raises(ValueError, match='outside experiment'):
        exporter.export(old, new, Path('unused'), Path('unused'), Path('unused'), new / 'output')
    assert not (new / 'output').exists()
