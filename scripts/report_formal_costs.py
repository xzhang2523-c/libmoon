"""Report final call costs and development search costs after full final audit."""
from pathlib import Path
import sys
import argparse
import hashlib
import itertools

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_formal_evaluation import read,verify_hashes,validate_preparation,process_grid,identity
from scripts.formal_cost_summary import aggregate
from scripts.benchmark_vlmop1 import write_json


def generate(source,output):
    source=Path(source);output=Path(output)
    protocol=read(source/'protocol.json');jobs=protocol['plan']['jobs']
    missing=[j for j in jobs if j['status']!='development_failed' and not (source/'runs'/j['job_id']/'result.json').exists()]
    if missing:raise ValueError(f'Final grid incomplete: {len(missing)} missing; no cost table produced')
    validate_preparation(protocol['plan'])
    verify_hashes(ROOT,protocol['source_sha256'])
    audit=process_grid(protocol,source)
    assert audit['full_grid_complete']
    records=[read(source/'runs'/j['job_id']/'result.json') if j['status']!='development_failed'
             else dict(identity(j,protocol),status='development_failed') for j in jobs]
    final=aggregate(records,jobs,phase='evaluation')
    dev=ROOT/'benchmarks/formal-synthetic-development'
    config=read(dev/'protocol.json')['synthetic']
    development_jobs=[dict(task=t['id'],method=m['id'],seed=s,learning_rate=lr)
                      for t,m,s,lr in itertools.product(config['development_tasks'],config['methods'],
                                                        config['development_seeds'],config['learning_rates'])]
    development_records=[read(p) for p in sorted((dev/'runs').glob('*/result.json'))]
    development=aggregate(development_records,development_jobs,phase='development')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'costs.json',dict(protocol_digest=audit['protocol_digest'],evaluation=final,development=development,
                                      source_results={j['job_id']:hashlib.sha256((source/'runs'/j['job_id']/'result.json').read_bytes()).hexdigest()
                                                      for j in jobs if j['status']!='development_failed'}))
    lines=['# Recorded computation costs','','Objective evaluation limits are equal; gradient work and solver work are separate. No wall-clock ranking.','',
           '| Task | Method | Complete runs | Points/run | Jacobian batches/run | VJP/run | Backward/run | Solver requests/run |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    fields=['objective_points','jacobian_batches','autograd_vjp_calls','autograd_backward_calls','solver_requests']
    for group in final['groups']:
        values=group['full_group_per_run_cost']
        cells=['unavailable']*len(fields) if values is None else [f"{values[f]['mean']:.6g}" for f in fields]
        lines.append('| '+f"{group['task']} | {group['method']} | {group['completed']}/{group['planned']} | "+' | '.join(cells)+' |')
    lines+=['','## Development search cost','','All learning-rate candidates count toward development cost; these are not final evaluation runs.','',
            '| Task | Method | Recorded trials | Total objective points | Total independent solver requests |','| --- | --- | ---: | ---: | ---: |']
    for group in development['groups']:
        total=group['recorded_total'] or {}
        lines.append(f"| {group['task']} | {group['method']} | {group['recorded']}/{group['planned']} | {total.get('objective_points','unknown')} | {total.get('solver_requests','unknown')} |")
    lines+=['','Detailed per-run mean/sample-SD/range, backend layers, gradient classification and failed-run costs are in costs.json. Missing costs are unknown, not zero.']
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'benchmarks/formal-synthetic-evaluation')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/formal-synthetic-costs')
    args=parser.parse_args();generate(args.input,args.output)
