"""Summarize frozen suite arrays without rerunning or changing optimization."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('benchmarks/synthetic-suite'))
    output = parser.parse_args().input.resolve()
    rows = []
    for path in sorted((output / 'runs').rglob('result.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        if record['status'] != 'ok':
            continue
        with np.load(path.with_name('arrays.npz'), allow_pickle=False) as arrays:
            x, y = arrays['x'], arrays['y']
            zdt = record['problem'].startswith('ZDT')
            row = {key: record[key] for key in ('problem', 'method', 'seed')}
            row.update(f1_min=float(y[:, 0].min()), f1_max=float(y[:, 0].max()),
                       f2_min=float(y[:, 1].min()), f2_max=float(y[:, 1].max()),
                       zdt_g_mean=float((1 + 9*x[:, 1:].mean(1)).mean()) if zdt else None,
                       zdt_f1_lower_count=int((x[:, 0] <= 1.01e-5).sum()) if zdt else None,
                       initial_igd=record['history'][0]['igd'], final_igd=record['metrics']['igd'],
                       last_50_steps_igd_change=record['history'][-1]['igd']-record['history'][-2]['igd'])
            rows.append(row)
    if not rows:
        raise ValueError('No successful results')
    with (output / 'diagnostics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved diagnostics for {len(rows)} successful runs')


if __name__ == '__main__':
    main()
