"""Reconcile the frozen per-seed summary and CSV before rendering the paper table."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


METHODS = ('ls', 'tche', 'mgda', 'epo', 'pmgda', 'nsga2')
TASKS = tuple(f'dtlz{i}-m{m}' for i in range(1, 5) for m in (3, 5))


def check_groups(records, summary):
    expected = {(t, m, s) for t in TASKS for m in METHODS for s in range(410, 420)}
    observed = [(r['task'], r['method'], r['seed']) for r in records]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError('Expected exactly the fixed 480 unique seed identities')
    groups = {(r['task'], r['method']): r for r in summary}
    if len(summary) != 48 or set(groups) != {(t, m) for t in TASKS for m in METHODS}:
        raise ValueError('Expected all 48 summary groups')
    for (task, method), row in groups.items():
        seeds = [r for r in records if (r['task'], r['method']) == (task, method)]
        if any(r['status'] not in ('completed', 'algorithm_error') for r in seeds):
            raise ValueError('Unexpected evaluation status')
        completed = sum(r['status'] == 'completed' for r in seeds)
        if (int(row['planned']), int(row['completed']), int(row['failed']),
                int(row['missing']), int(row['blocked'])) != (10, completed, 10-completed, 0, 0):
            raise ValueError('Summary outcome counts differ')
        if row['comparison_eligible'] != str(completed == 10):
            raise ValueError('Summary eligibility differs')
        for metric in ('hv', 'igd_plus'):
            if completed != 10:
                if row[metric+'_mean'] or row[metric+'_sample_std']:
                    raise ValueError('Incomplete group must not contain success-subset statistics')
                continue
            values = [r['metrics'][metric] for r in seeds]
            if not all(math.isfinite(v) for v in values):
                raise ValueError('Nonfinite metric')
            for suffix, value in (('_mean', statistics.mean(values)),
                                  ('_sample_std', statistics.stdev(values))):
                if not math.isclose(float(row[metric+suffix]), value, rel_tol=1e-12, abs_tol=1e-14):
                    raise ValueError(f'Summary statistic differs: {task}/{method}/{metric}{suffix}')
    return groups


def render(groups):
    lines = [r'\begin{table}[t]', r'\centering',
        r'\caption{IGD$^+$ (lower is better) on DTLZ1--4 with three or five objectives. '
        r'Entries are mean $\pm$ sample standard deviation over ten seeds at 32,032 '
        r'objective evaluations per run. Incomplete groups show the number of completed runs. '
        r'The relative performance of the methods varies across problems.}',
        r'\label{tab:dtlz}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{lrrrrrr}', r'\toprule',
        r'Task & LS & Tchebycheff & MGDA & EPO & PMGDA & NSGA-II \\', r'\midrule']
    for task in TASKS:
        cells = []
        for method in METHODS:
            row = groups[task, method]
            if row['comparison_eligible'] != 'True':
                cells.append(r'\textit{'+row['completed']+r'/10}')
            else:
                cells.append(r"\shortstack{"+f"${float(row['igd_plus_mean']):.4f}$"+r"\\"+f"$\\pm{float(row['igd_plus_sample_std']):.4f}$"+"}")
        lines.append(task.upper().replace('-M', ', ')+' & '+' & '.join(cells)+r' \\')
    caption, label = lines[2:4]
    del lines[2:4]
    return '\n'.join(lines+[r'\bottomrule', r'\end{tabular}', caption, label, r'\end{table}'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--manuscript', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    seed_path, csv_path = args.results/'per-seed.json', args.results/'comparison.csv'
    records = json.loads(seed_path.read_text(encoding='utf-8'))
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        groups = check_groups(records, list(csv.DictReader(stream)))
    table = render(groups)
    start, end = '% BEGIN GENERATED DTLZ TABLE', '% END GENERATED DTLZ TABLE'
    text = args.manuscript.read_text(encoding='utf-8')
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError('Manuscript must contain exactly one pair of table markers')
    before, rest = text.split(start)
    _, after = rest.split(end)
    args.manuscript.write_text(before+start+'\n'+table+'\n'+end+after, encoding='utf-8')
    receipt = dict(records=len(records), groups=len(groups),
        complete_groups=sum(r['comparison_eligible'] == 'True' for r in groups.values()),
        metric='igd_plus', statistics='mean and sample standard deviation; complete groups only',
        validation='Recomputed summary statistics from saved per-seed metrics; no training rerun',
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (seed_path, csv_path)},
        table_sha256=hashlib.sha256(table.encode()).hexdigest())
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print('Verified 480 seed identities and 48 HV/IGD+ groups; rendered IGD+ table')


if __name__ == '__main__':
    main()
