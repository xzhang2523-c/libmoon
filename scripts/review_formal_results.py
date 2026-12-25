"""Check reported moments against raw results and inspect the ZDT2 MGDA collapse."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / 'reports/formal-synthetic-interpretation-check.json'
    summary_path = ROOT / 'reports/formal-synthetic-summary/summary.json'
    summary = json.loads(summary_path.read_text())
    records = []
    collapse = []
    identities = {}
    for path in sorted((ROOT / 'benchmarks/formal-synthetic-evaluation/runs').glob('*/result.json')):
        record = json.loads(path.read_text())
        assert record['status'] == 'completed'
        identities[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(record)
        if (record['task'], record['method']) != ('zdt2-n30', 'mgda'):
            continue
        arrays = path.parent / 'arrays.npz'
        assert hashlib.sha256(arrays.read_bytes()).hexdigest() == record['artifacts']['arrays.npz']
        with np.load(arrays) as data:
            x, y = data['x'], data['y']
            assert x.shape == (16, 30) and np.all(x == 1e-5)
            g = 1 + 9 * x[:, 1:].mean(axis=1)
            expected_y = np.column_stack([x[:, 0], g * (1 - (x[:, 0] / g)**2)])
            np.testing.assert_allclose(y, expected_y, rtol=0, atol=1e-14)
            assert np.unique(y, axis=0).shape == (1, 2)
            collapse.append(dict(seed=record['seed'], final_objective=y[0].tolist(),
                                 unique_final_solutions=1, all_coordinates_equal=1e-5,
                                 initial_sha256=hashlib.sha256(data['initial'].tobytes()).hexdigest(),
                                 arrays_sha256=record['artifacts']['arrays.npz']))
    assert len(records) == 240 and len(summary['groups']) == 24
    for group in summary['groups']:
        rows = [r for r in records if (r['task'], r['method']) == (group['task'], group['method'])]
        assert sorted(r['seed'] for r in rows) == list(range(100, 110))
        for metric in ('hv', 'igd_plus'):
            values = np.array([r['metrics'][metric] for r in rows])
            reported = group['quality'][metric]
            np.testing.assert_allclose([values.mean(), values.std(ddof=1)],
                                       [reported['mean'], reported['sample_std']], rtol=0, atol=1e-15)
    assert len(collapse) == 10 and len({r['initial_sha256'] for r in collapse}) == 10
    result = dict(status='passed', raw_runs=240, checked_metric_mean_std_pairs=48,
                  summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                  result_sha256=identities, mgda_zdt2=sorted(collapse, key=lambda r: r['seed']),
                  interpretation='Distinct initializations all end at the same clamped lower corner. Zero quality variance is real for this configuration, not evidence of front coverage.',
                  scope='Checks moments and observed endpoint; not an independent optimizer replay or a general MGDA failure claim.')
    with output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(f'240 raw runs / 48 mean-std pairs verified; 10 distinct MGDA initializations collapse: {output}')


if __name__ == '__main__':
    main()
