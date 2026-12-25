"""Create final statistical tables only after the complete raw grid passes audit."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_formal_evaluation import read,verify_hashes,validate_preparation,process_grid,identity
from scripts.formal_statistics import summarize
from scripts.benchmark_vlmop1 import write_json


def generate(source, output):
    source=Path(source);output=Path(output)
    protocol=read(source/'protocol.json')
    jobs=protocol['plan']['jobs']
    # Fail early on incomplete production, without computing partial quality.
    missing=[j['job_id'] for j in jobs if j['status']!='development_failed'
             and not (source/'runs'/j['job_id']/'result.json').exists()]
    if missing:raise ValueError(f'Final grid incomplete: {len(missing)} jobs missing; no statistical table produced')
    validate_preparation(protocol['plan'])
    verify_hashes(ROOT,protocol['source_sha256'])
    audit=process_grid(protocol,source)
    if not audit['full_grid_complete']:raise ValueError('Complete raw audit required')
    # Read statistics settings from the original archived design, not a mutable
    # working-copy JSON that may later acquire new tabular recipes.
    development=ROOT/'benchmarks/formal-synthetic-development'
    development_protocol=read(development/'protocol.json')
    with zipfile.ZipFile(development/'source.zip') as archive:
        raw=archive.read('design/evaluation_protocol.json')
    assert hashlib.sha256(raw).hexdigest()==development_protocol['design_sha256']
    statistics=json.loads(raw)['statistics']
    records=[]
    for job in jobs:
        if job['status']=='development_failed':
            records.append(dict(identity(job,protocol),status='development_failed'))
        else:records.append(read(source/'runs'/job['job_id']/'result.json'))
    config=protocol['plan']['synthetic']
    result=summarize(records,[t['id'] for t in config['evaluation_tasks']],
                     [m['id'] for m in config['methods']]+['nsga2'],config['evaluation_seeds'],
                     replicates=statistics['bootstrap_replicates'],analysis_seed=statistics['analysis_seed'])
    result['protocol_digest']=audit['protocol_digest']
    result['source_result_sha256']={j['job_id']:hashlib.sha256((source/'runs'/j['job_id']/'result.json').read_bytes()).hexdigest()
                                    for j in jobs if j['status']!='development_failed'}
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'summary.json',result)
    lines=['# Final synthetic quality summaries','','Seed is the repetition unit. Main quality is unavailable for any incomplete method group.',
           'Intervals are 95% percentile bootstrap intervals of means, using 10,000 resamples. No multiplicity-adjusted significance claim.','',
           '| Task | Method | Completed | HV mean (sample SD) [95% CI] | IGD+ mean (sample SD) [95% CI] |',
           '| --- | --- | ---: | --- | --- |']
    def fmt(value):
        if value is None:return 'unavailable'
        return f"{value['mean']:.6g} ({value['sample_std']:.6g}) [{value['mean_ci95'][0]:.6g}, {value['mean_ci95'][1]:.6g}]"
    for group in result['groups']:
        quality=group['quality'] or {}
        lines.append(f"| {group['task']} | {group['method']} | {group['completed']}/{group['planned']} | {fmt(quality.get('hv'))} | {fmt(quality.get('igd_plus'))} |")
    lines+=['','## Predeclared paired differences','','Left minus right: positive HV favors left; negative IGD+ favors left.','',
            '| Task | Left − right | Available pairs | HV difference | IGD+ difference |','| --- | --- | ---: | --- | --- |']
    for contrast in result['contrasts']:
        quality=contrast['quality_difference'] or {}
        lines.append(f"| {contrast['task']} | {contrast['left']} − {contrast['right']} | {len(contrast['available_pair_seeds'])}/{contrast['planned_pairs']} | {fmt(quality.get('hv'))} | {fmt(quality.get('igd_plus'))} |")
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'benchmarks/formal-synthetic-evaluation')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/formal-synthetic-summary')
    args=parser.parse_args()
    result=generate(args.input,args.output)
    print(f"Summarized {result['recorded']} records; output {args.output}")
