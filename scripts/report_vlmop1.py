"""Aggregate all declared seeds, plot recorded solutions, and update README."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_vlmop1 import analytic_front, config_digest, method_label, metrics, write_json

import matplotlib.pyplot as plt
import numpy as np

COLORS = {'grad': '#2364AA', 'psl': '#D66B24'}
METRIC_KEYS = ('hv', 'igd', 'gd', 'ps_distance', 'nondominated_unique', 'train_seconds')


def aggregate(folder, allow_incomplete=False):
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    fingerprint = config_digest(config)
    records = []
    rows = []
    for method in config['methods']:
        group = []
        missing = []
        for seed in config['seeds']:
            path = folder / 'runs' / method / f'seed-{seed}' / 'result.json'
            if not path.exists():
                if not allow_incomplete:
                    raise ValueError(f'Incomplete benchmark: missing {path}')
                missing.append(seed)
                continue
            record = json.loads(path.read_text(encoding='utf-8'))
            if record['config_sha256'] != fingerprint or record['method'] != method or record['seed'] != seed:
                raise ValueError(f'Mismatched result metadata: {path}')
            if record['status'] not in ('ok', 'failed'):
                raise ValueError(f'Incomplete result: {path}')
            if record['status'] == 'ok':
                data = np.load(path.with_name('solutions.npz'))
                calculated = metrics(data['y'], analytic_front(config['reference_points']), config['hv_reference'])
                for key, value in calculated.items():
                    if not np.isclose(record['metrics'][key], value, rtol=1e-8, atol=1e-10):
                        raise ValueError(f'Recorded {key} does not match raw objectives: {path}')
            group.append(record)
            records.append(record)
        good = [r for r in group if r['status'] == 'ok']
        row = dict(method=method, label=method_label(method), family=method.split('_')[0],
                   passed=len(good), expected=len(config['seeds']), missing_seeds=missing,
                   failures=[{'seed': r['seed'], 'error': r.get('error')}
                                                                for r in group if r['status'] != 'ok'])
        # A partial subset of successful seeds is not presented as a complete score.
        for key in METRIC_KEYS:
            values = [r[key] if key == 'train_seconds' else r['metrics'][key] for r in good]
            complete = len(good) == row['expected']
            row[key + '_mean'] = float(np.mean(values)) if complete else None
            row[key + '_std'] = float(np.std(values, ddof=1)) if complete and len(group) > 1 else None
        row['diagnostics'] = {}
        for record in good:
            for key, value in record.get('diagnostics', {}).items():
                row['diagnostics'][key] = row['diagnostics'].get(key, 0) + value
        rows.append(row)
    return config, records, rows


def score(row, key, precision=4):
    value, deviation = row[key + '_mean'], row[key + '_std']
    if value is None:
        return '—'
    if key in ('igd', 'gd', 'ps_distance'):
        return f'{value:.3e}' + (f' ± {deviation:.1e}' if deviation is not None else '')
    return f'{value:.{precision}f}' + (f' ± {deviation:.{precision}f}' if deviation is not None else '')


def table(rows, family):
    text = '| Method | Runs OK | Failed | Missing | HV ↑ | IGD ↓ | Solve time (s) |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for row in rows:
        if row['family'] == family:
            text += f"| {row['label']} | {row['passed']}/{row['expected']} | {len(row['failures'])} | {len(row['missing_seeds'])} | {score(row, 'hv')} | {score(row, 'igd')} | {score(row, 'train_seconds', 2)} |\n"
    return text


def front_plot(folder, config, rows, family):
    selected = [r for r in rows if r['family'] == family]
    if not selected:
        return
    columns = 4 if family == 'psl' else 5
    nrows = math.ceil(len(selected) / columns)
    seed = config['seeds'][0]  # Predeclared first seed, never best-run selection.
    fig, axes = plt.subplots(nrows, columns, figsize=(columns * 3.2, nrows * 3.15), squeeze=False)
    reference = analytic_front()
    largest = 1.08
    for row in selected:
        path = folder / 'runs' / row['method'] / f'seed-{seed}' / 'solutions.npz'
        if path.exists():
            largest = max(largest, float(np.load(path)['y'].max()) * 1.04)
    for ax, row in zip(axes.flat, selected):
        ax.plot(reference[:, 0], reference[:, 1], color='#94A3B8', lw=1.8, label='Analytic front')
        record_path = folder / 'runs' / row['method'] / f'seed-{seed}' / 'result.json'
        record = json.loads(record_path.read_text()) if record_path.exists() else None
        if record is not None and record['status'] == 'ok':
            data = np.load(folder / 'runs' / row['method'] / f'seed-{seed}' / 'solutions.npz')
            ax.scatter(data['y'][:, 0], data['y'][:, 1], color=COLORS[family], s=23, alpha=.85,
                       edgecolors='white', linewidth=.35, zorder=3, label='Returned solutions')
            ax.text(.96, .93, f"HV {record['metrics']['hv']:.4f}", transform=ax.transAxes,
                    ha='right', va='top', fontsize=8, color='#334155')
        else:
            ax.text(.5, .5, 'NOT COMPLETED' if record is None else 'FAILED\n(see diagnostics)', transform=ax.transAxes, ha='center',
                    va='center', fontsize=10, color='#B91C1C')
        ax.set(title=row['label'], xlim=(-.04, largest), ylim=(-.04, largest), xlabel='$f_1$', ylabel='$f_2$')
        ax.set_aspect('equal')
        ax.grid(alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in list(axes.flat)[len(selected):]:
        ax.set_visible(False)
    title = 'Gradient methods' if family == 'grad' else 'Pareto set learning'
    fig.suptitle(f"VLMOP1 · {title}\nSeed {seed} · {config['solutions']} returned solutions · {config['steps']} updates", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(folder / f'{family}-fronts.png', dpi=160, facecolor='white')
    fig.savefig(folder / f'{family}-fronts.svg', facecolor='white')
    plt.close(fig)


def convergence_plot(folder, records, rows):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for i, family in enumerate(('grad', 'psl')):
        selected = [r for r in rows if r['family'] == family and r['passed'] == r['expected']]
        colors = plt.cm.tab20(np.linspace(0, .95, len(selected)))
        for row, color in zip(selected, colors):
            runs = [r for r in records if r['method'] == row['method']]
            steps = [h['step'] for h in runs[0]['history']]
            for j, key in enumerate(('hv', 'igd')):
                values = np.array([[h[key] for h in r['history']] for r in runs])
                mean = values.mean(axis=0)
                std = values.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(mean)
                axes[i, j].plot(steps, mean, label=row['label'], color=color, lw=1.3)
                axes[i, j].fill_between(steps, np.maximum(mean - std, 1e-8), mean + std, color=color, alpha=.06)
        axes[i, 0].set(ylabel='Hypervolume ↑', title=('Gradient methods' if family == 'grad' else 'PSL') + ' · HV')
        axes[i, 1].set(ylabel='IGD ↓', title=('Gradient methods' if family == 'grad' else 'PSL') + ' · IGD', yscale='log')
        if selected:
            axes[i, 1].legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=7.5, frameon=False)
        else:
            for ax in axes[i]:
                ax.text(.5, .5, 'No complete configurations', transform=ax.transAxes, ha='center')
    for ax in axes.flat:
        ax.set_xlabel('Optimizer updates (different computational costs)')
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('VLMOP1 convergence · mean and ±1 sample standard deviation', fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(folder / 'convergence.png', dpi=160, facecolor='white')
    fig.savefig(folder / 'convergence.svg', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'benchmarks/vlmop1')
    parser.add_argument('--update-readme', action='store_true')
    parser.add_argument('--allow-incomplete', action='store_true',
                        help='Publish available records, marking missing seeds without aggregate scores')
    args = parser.parse_args()
    folder = args.input.resolve()
    # Links in the repository README must follow the actual result directory.
    # Keep external report directories usable without updating that README.
    try:
        report_link = folder.relative_to(ROOT).as_posix()
    except ValueError:
        if args.update_readme:
            parser.error('--update-readme requires a result directory inside the repository')
        report_link = folder.as_posix()
    config, records, rows = aggregate(folder, allow_incomplete=args.allow_incomplete)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titleweight': 'bold'})
    for family in ('grad', 'psl'):
        front_plot(folder, config, rows, family)
    convergence_plot(folder, records, rows)
    for figure in folder.glob('*.svg'):
        figure.write_text('\n'.join(line.rstrip() for line in figure.read_text(encoding='utf-8').splitlines()) + '\n',
                          encoding='utf-8')
    oracle = metrics(analytic_front(config['solutions']), analytic_front(config['reference_points']), config['hv_reference'])
    summary = dict(config_sha256=config_digest(config), runs=len(records), successful_runs=sum(r['status'] == 'ok' for r in records),
                   planned_runs=len(config['methods']) * len(config['seeds']),
                   missing_runs=sum(len(row['missing_seeds']) for row in rows),
                   failed_runs=sum(r['status'] == 'failed' for r in records),
                   analytic_continuous_hv=config['hv_reference'][0] * config['hv_reference'][1] - 1 / 6,
                   uniform_pareto_parameter_oracle=oracle, methods=rows)
    write_json(folder / 'summary.json', summary)
    fields = ['method', 'family', 'seed', 'status', 'train_seconds', 'hv', 'igd', 'gd', 'ps_distance', 'nondominated_unique', 'error']
    with (folder / 'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            flat = dict(record, **record.get('metrics', {}))
            writer.writerow({key: flat.get(key, '') for key in fields})
    fields = ['method', 'label', 'family', 'passed', 'expected', 'missing_seeds'] + [key + suffix for key in METRIC_KEYS for suffix in ('_mean', '_std')]
    with (folder / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)
    gradient_table, psl_table = table(rows, 'grad'), table(rows, 'psl')
    observations = []
    for family, title in [('grad', 'Gradient'), ('psl', 'PSL')]:
        valid = [r for r in rows if r['family'] == family and r['hv_mean'] is not None]
        if valid:
            hv_best = max(valid, key=lambda r: r['hv_mean'])
            igd_best = min(valid, key=lambda r: r['igd_mean'])
            observations.append(f"- {title}: highest observed mean HV **{hv_best['label']} ({hv_best['hv_mean']:.6f})**; "
                                f"lowest mean IGD **{igd_best['label']} ({igd_best['igd_mean']:.6f})**.")
    findings = '\n'.join(observations)
    availability = (f"**Partial release:** {summary['missing_runs']} planned runs have no completed result. "
                    "Missing results are not algorithm failures. "
                    "No aggregate score is shown unless every declared seed succeeded."
                    if summary['missing_runs'] else 'All planned runs have a recorded outcome.')
    source_note = ('These measurements use frozen source. '
                   f'[Source snapshot and subsequent changes]({report_link}/SOURCE_SNAPSHOT.md).'
                   if (folder / 'SOURCE_SNAPSHOT.md').exists() else '')
    compact = f'''<!-- VLMOP1-BENCHMARK:START -->
### VLMOP1 benchmark: gradient methods and Pareto set learning

{source_note}

Planned CPU benchmark: **{len(rows)} configurations × {len(config['seeds'])} seeds = {summary['planned_runs']} runs**.
Available records: **{len(records)}**; successful: **{summary['successful_runs']}**; failed: **{summary['failed_runs']}**;
missing: **{summary['missing_runs']}**. Successful runs contain finite, feasible solutions.

{availability}

The protocol specifies {config['steps']} Adam updates and {config['solutions']} returned solutions on the
{config['n_var']}-variable quadratic VLMOP1 problem. Values are **mean ± sample standard deviation** over all declared seeds.
Missing scores denote incomplete configurations or failures; the table distinguishes them.
This is a controlled implementation benchmark, not a claim to reproduce a paper's published table or settings.

HV uses the fixed reference **(1.1, 1.1)**; IGD uses {config['reference_points']:,} analytic reference points.
The continuous-front HV is **{summary['analytic_continuous_hv']:.6f}**; a {config['solutions']}-point exact front sampled uniformly in
its Pareto parameter gives **HV {oracle['hv']:.6f}, IGD {oracle['igd']:.6f}** (a resolution baseline, not a trained method).

{findings}

These observations compare only configurations with every seed completed under this fixed budget,
without a statistical-significance claim or a universal ranking.

#### Gradient methods

{gradient_table}
![VLMOP1 gradient-method solution sets, seed 0]({report_link}/grad-fronts.png)

#### Pareto set learning

{psl_table}
![VLMOP1 PSL solution sets, seed 0]({report_link}/psl-fronts.png)

The figures show **seed {config['seeds'][0]} selected in advance**, not each method's best run.
Gray curves are the analytic front; blue/orange points are actual returned solutions.
The PSL protocol evaluates models on a fixed preference grid and trains on sampled Dirichlet preferences;
rows with no completed records are planned configurations, not measured PSL results.
Equal update counts do **not** mean equal objective-evaluation counts or computational cost. Timings are observed
CPU solve wall times on a shared host with {config['workers']} concurrent method processes; they are not isolated speed rankings.

[Full protocol, limitations and failure diagnostics]({report_link}/README.md) ·
[Convergence curves]({report_link}/convergence.png) ·
[All per-seed results]({report_link}/results.csv) ·
[Machine-readable summary]({report_link}/summary.json)

```bash
python scripts/benchmark_vlmop1.py --output benchmarks/vlmop1-reproduced --workers {config['workers']}
python scripts/report_vlmop1.py --input benchmarks/vlmop1-reproduced
```

The runner preserves failed runs and returns a nonzero exit code if any method fails;
run the reporting command afterward to include those failures in the report.
To regenerate this report without launching training:
`python scripts/report_vlmop1.py --input {report_link}{' --allow-incomplete' if summary['missing_runs'] else ''} --update-readme`.
<!-- VLMOP1-BENCHMARK:END -->'''
    (folder / 'readme-section.md').write_text(compact + '\n', encoding='utf-8')
    diagnostics = '\n'.join(f"- **{r['label']}**: `{json.dumps(r['diagnostics'], sort_keys=True)}`" for r in rows if r['diagnostics'])
    failures = '\n'.join(f"- **{r['label']}**, seed {f['seed']}: {f['error']}" for r in rows for f in r['failures']) or 'No failed runs.'
    missing_runs = '\n'.join(f"- **{r['label']}**: seeds {r['missing_seeds']}" for r in rows if r['missing_seeds']) or 'None.'
    strict_lp = config.get('lp_failure_policy') == 'raise'
    lp_protocol = (
        'PMGDA uses core defaults h_eps=0.01 and sigma=0.95; explicit constructor overrides are effective. '
        'EPO and PMGDA raise on LP failures rather than substitute another direction. '
        'Gradient history records completed updates (post_update). The algorithms were not retuned for this run.'
        if strict_lp else
        'PMGDA uses the existing core settings h_eps=0.01 and sigma=0.95; constructor-level legacy parameters '
        'are not treated as effective core settings. EPO and PMGDA use the frozen implementation\'s fallback '
        'behavior, with fallback counts recorded below. The algorithms were not retuned to improve their ranking.'
    )
    lp_diagnostics = (
        'Counts below are summed across successful seeds. In this protocol, fallback counters are compatibility '
        'fields and must remain zero: an LP failure raises and produces a failed run. Inspect each failed '
        'run\'s result.json and solver.log for the error; successful-run counters do not summarize failed attempts.'
        if strict_lp else
        'Counts below are summed across successful seeds; inspect per-seed JSON for details. Fallback means the '
        'repository used its backup direction after an LP exception, so a nonzero count is not an exact LP-only '
        'run. lp_nonoptimal records a non-optimal CVXOPT status even when a direction was returned.'
    )
    full = f'''# VLMOP1 benchmark protocol and results

{source_note.replace(report_link + '/SOURCE_SNAPSHOT.md', 'SOURCE_SNAPSHOT.md')}

## Scope

{availability}

This benchmark executes this checkout's implementations, including its scalarization conventions,
decision-space EPO/PMGDA weights in PSL, Adam optimizer and network architecture. It is not a line-for-line
verification of all original papers. The LibMOON paper's PSL example uses VLMOP2; the current experiment
uses the user's requested quadratic VLMOP1. Method variants are not counted as independent research papers.
No hyperparameters were selected from these test seeds and no best-iteration checkpoints were selected.

## Exact problem and reference

We use the class `libmoon.problem.synthetic.vlmop.VLMOP1`, with d={config['n_var']}, x in [-1,1]^d,
f1(x)=||x-1/sqrt(d)||²/4 and f2(x)=||x+1/sqrt(d)||²/4 (minimization).
The exact Pareto set is x(t)=(2t-1)/sqrt(d) times the all-ones vector, 0≤t≤1;
the exact front is ((1-t)²,t²). A separate analytic implementation supplies {config['reference_points']} reference points,
uniformly spaced in **t**, not in arc length. [reference_front.csv](reference_front.csv) stores them.
The old VLMOP1/VLMOP2 `problem_name` strings were exchanged; the names are corrected without exchanging formulas.
Other libraries can use different VLMOP1 conventions, so the formulas above define this benchmark.

HV is measured with reference {config['hv_reference']} using pymoo. The analytic continuous-front HV is
{summary['analytic_continuous_hv']:.9f}. The exact {config['solutions']}-point uniform-t front has HV={oracle['hv']:.9f}
and IGD={oracle['igd']:.9f}; this is an illustration of finite-set resolution, not an optimal-HV distribution.
IGD is the mean Euclidean nearest-neighbor distance from the analytic reference to the returned nondominated
unique front. GD is the mean distance from **all** returned points to the reference; no dominated points are
discarded for GD. `ps_distance` is the exact mean decision-space distance to the Pareto line segment.
HV uses all returned points (dominated points do not increase it). Returned cardinality is fixed at
{config['solutions']} even if several outputs coincide. No reference/oracle solutions are inserted into learned sets.

## Frozen protocol

- Seeds: {config['seeds']}; float32 training, float64 metric calculations, CPU, one Torch thread per process.
- {config['steps']} updates for both families; no early stopping, no best-iteration selection.
- Gradient methods: Adam lr={config['gradient_lr']}; {config['solutions']} independent initial decisions drawn uniformly
  from the full box with the same initial array for every method under each seed.
- Preferences: {config['solutions']} evenly spaced simplex vectors, endpoints clipped to {config['preference_epsilon']}.
  This avoids inverse-weight singularities. Some scalarizers interpret these vectors differently; the
  benchmark compares coverage/quality, not preference alignment between different conventions.
- PSL: Adam lr={config['psl_lr']}, batch={config['batch_size']}, fresh Dirichlet(1,1) samples per update;
  four 256-unit ReLU hidden layers and sigmoid output mapped to [-1,1]^d. Same initial network and preference
  random sequence for each PSL method under the same seed. Evaluation uses a fixed grid rather than training batches.
- Smooth Tche/mTche mu=0.1; PBI coefficient=1; COSMOS coefficient=8; pNorm p=2;
  repository AASF is smooth inverse-weight Tche plus 0.1 times LS. These are unretuned defaults.
- GradHV uses the explicit reference {config['hv_reference']} for its gradient computation too.
- UMOD performs preference adaptation every {config['umod_interval']} iterations after iteration zero,
  using {config['umod_fit_steps']} surrogate-fit steps and {config['umod_adjust_steps']} preference-adjustment steps.
  This is a disclosed short-budget variant, not the solver's default 2000-step inner schedule.
- {lp_protocol}
- Equal iterations/returned-set size do not imply equal function-evaluation or gradient budgets: direct
  optimization and model training have different computation, and UMOD has extra inner updates.
- Timing is the repository solve call, excluding imports, model construction, external checkpoint metrics
  and final report generation. Internal solver history/plotting and UMOD work remain included.
  {config['workers']} methods run concurrently, so wall times are descriptive, not dedicated-hardware speed measurements.

## Results

Recorded runs: **{len(records)}/{summary['planned_runs']}**; successful: **{summary['successful_runs']}**;
failed: **{summary['failed_runs']}**; missing: **{summary['missing_runs']}**.
Tables require all {len(config['seeds'])} declared seeds, with sample standard deviation (`ddof=1`).
A method with any failed or missing seed gets no aggregate performance score.

{findings}

These compare complete configurations only, not all planned methods, and are not a statistical-significance test or a universal ranking.

### Gradient methods

{gradient_table}
![Gradient fronts](grad-fronts.png)

### Pareto set learning

{psl_table}
![PSL fronts](psl-fronts.png)

### Convergence

![Mean convergence and variability](convergence.png)

All frontier panels show the prespecified first seed, {config['seeds'][0]}. Convergence plots show
mean ± one sample standard deviation for complete configurations only. Missing/failed runs are retained below.
Poor coverage and nonconvergence are reported as observed; successful execution alone does not establish convergence.

## Failures and solver diagnostics

{failures}

## Missing results

Missing means no completed `result.json`; a run may have been interrupted or never started.
It is not assigned a failure or a zero score. Raw per-seed CSV includes completed outcomes only;
the summary lists every planned configuration and its missing seeds.

{missing_runs}

## Solver diagnostics

`InvAgg` uses fractional powers of (1-f). It requires f<1 with its default z=1. Uniform box initialization
can violate that domain; no special warm start or clamping is supplied just to rescue this method.
PSL-InvAgg can behave differently because its initial network outputs are near the box center.

{lp_diagnostics}

{diagnostics}

## Reproduce and inspect

Install the CPU dependencies from [the testing guide](../../docs/TESTING.md), then from the repository root:

```bash
python scripts/benchmark_vlmop1.py --output benchmarks/vlmop1-reproduced --workers {config['workers']}
python scripts/report_vlmop1.py --input benchmarks/vlmop1-reproduced
```

The first command exits nonzero when any configured run fails; the second still generates a complete report.
For an interrupted experiment, add `--allow-incomplete` to the reporting command to label missing results.
`--methods`, `--seeds`, `--steps`, `--solutions` and learning-rate flags support explicitly different experiments.
Do not mix protocols in one directory: resumption requires identical configuration and source-file SHA-256 hashes.
The source hashes and actual arguments are in [config.json](config.json); Python, CPU and package versions are
in [environment.json](environment.json) and [environment.txt](environment.txt).
The recorded Git SHA is the base commit before the benchmark changes; file hashes identify the actual executed code.

- [Per-seed metrics](results.csv), [aggregate metrics including GD and Pareto-set distance](summary.csv),
  [JSON summary and diagnostics](summary.json).
- `runs/<method>/seed-<seed>/result.json`: status, seed, metrics, timing, convergence checkpoints and errors.
- `runs/<method>/seed-<seed>/solutions.npz`: final decisions/objectives and evaluation preferences;
  gradient runs also include every iteration's objective sets, PSL runs include training loss history.
- Solver logs are local artifacts and available from the manual benchmark workflow; generated PDFs are scratch diagnostics.
- PNG figures for README and editable/vector SVG figures are both included.

## References

- [LibMOON paper and method references](https://arxiv.org/html/2409.02969v1).
- [pymoo indicator definitions](https://pymoo.org/misc/indicators.html).
'''
    (folder / 'README.md').write_text(full, encoding='utf-8')
    if args.update_readme:
        readme = ROOT / 'README.md'
        text = readme.read_text(encoding='utf-8')
        start, end = '<!-- VLMOP1-BENCHMARK:START -->', '<!-- VLMOP1-BENCHMARK:END -->'
        if start in text:
            left, rest = text.split(start, 1)
            _, right = rest.split(end, 1)
            text = left + compact + right
        else:
            marker = '## 1.2 Multiobjective Multitask Learning'
            if marker not in text:
                raise ValueError('README insertion point was not found')
            text = text.replace(marker, compact + '\n\n' + marker, 1)
        readme.write_text(text, encoding='utf-8')
    print(json.dumps({'runs': len(records), 'successful': summary['successful_runs'], 'methods': len(rows),
                      'output': str(folder)}, indent=2))


if __name__ == '__main__':
    main()
