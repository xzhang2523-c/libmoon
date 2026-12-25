"""Check saved benchmark compatibility and variable-batch replay integrity."""
import hashlib
import json

import numpy as np
import pytest

from libmoon import benchmark


def _config(method):
    config = benchmark.default_config()
    config.update(seeds=[4], particles=3, epochs=2, front_samples=21, methods=[method])
    config['problems'] = [dict(name='VLMOP2', n_var=2, hv_ref=[2., 2.])]
    return config


def _replace_record_and_manifest(output, relative, record):
    path = output/relative
    path.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    manifest_path = output/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['records'][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')


def test_historical_rectangular_record_without_new_fields_still_replays(tmp_path):
    output = tmp_path/'legacy-record'
    benchmark.run_benchmark(_config('ls'), output, device='cpu')
    relative = 'VLMOP2/ls/seed-4/record.json'
    record = json.loads((output/relative).read_text())
    for key in ('attempted_objective_batches', 'attempted_point_evaluations', 'update_rule'):
        record.pop(key)
    _replace_record_and_manifest(output, relative, record)
    assert benchmark.verify_benchmark(output) == dict(runs=1, failed_runs=0, replay='passed')


def test_invalid_variable_batch_offsets_are_rejected_even_with_updated_hashes(tmp_path):
    output = tmp_path/'corrupt-offsets'
    benchmark.run_benchmark(_config('pmgda'), output, device='cpu')
    relative = 'VLMOP2/pmgda/seed-4/record.json'
    record = json.loads((output/relative).read_text())
    assert record['status'] == 'completed'
    archive = (output/relative).parent/'arrays.npz'
    with np.load(archive) as data:
        arrays = {name: data[name].copy() for name in data.files}
    assert 'trace_offsets' in arrays
    arrays['trace_offsets'][-1] -= 1
    np.savez_compressed(archive, **arrays)
    record['arrays_sha256'] = hashlib.sha256(archive.read_bytes()).hexdigest()
    _replace_record_and_manifest(output, relative, record)
    with pytest.raises(AssertionError):
        benchmark.verify_benchmark(output)
