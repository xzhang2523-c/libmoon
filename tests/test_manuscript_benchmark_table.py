"""Check that manuscript rendering rejects altered or incomplete evidence."""
import pytest

from scripts.build_manuscript_benchmark_table import METHODS, TASKS, check_groups, render


@pytest.fixture
def evidence():
    records, rows = [], []
    for task in TASKS:
        for method in METHODS:
            failed = {('dtlz1-m5', 'pmgda'): 2, ('dtlz4-m5', 'epo'): 1}.get((task, method), 0)
            for seed in range(410, 420):
                records.append(dict(task=task, method=method, seed=seed,
                    status='algorithm_error' if seed >= 420-failed else 'completed',
                    metrics={'hv': 1., 'igd_plus': 1.}))
            rows.append(dict(task=task, method=method, planned='10', completed=str(10-failed),
                failed=str(failed), missing='0', blocked='0', comparison_eligible=str(failed == 0),
                hv_mean='' if failed else '1', hv_sample_std='' if failed else '0',
                igd_plus_mean='' if failed else '1', igd_plus_sample_std='' if failed else '0'))
    return records, rows


def test_render_preserves_failed_group_counts(evidence):
    table = render(check_groups(*evidence))
    assert r'\textit{8/10}' in table
    assert r'\textit{9/10}' in table
    assert table.split(r'\midrule')[1].split(r'\bottomrule')[0].count(r'\pm') == 46


def test_duplicate_seed_rejected(evidence):
    records, rows = evidence
    records[-1] = records[0]
    with pytest.raises(ValueError, match='480 unique'):
        check_groups(records, rows)


def test_changed_statistic_rejected(evidence):
    records, rows = evidence
    rows[0]['igd_plus_mean'] = '0.001'
    with pytest.raises(ValueError, match='statistic differs'):
        check_groups(records, rows)


def test_success_subset_mean_rejected(evidence):
    records, rows = evidence
    row = next(r for r in rows if r['comparison_eligible'] == 'False')
    row['igd_plus_mean'] = '1.0'
    with pytest.raises(ValueError, match='success-subset'):
        check_groups(records, rows)
