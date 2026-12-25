"""Requalify every saved final run using the current shared prediction policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def worker(run,output,job_id):
    import numpy as np
    import torch
    from scripts import run_tabular_evaluation as base
    from scripts.tabular_test_evaluation import audit_test, predict, metrics
    from scripts.tabular_checkpoint import restore_checkpoint
    from libmoon.metrics.prediction import compare_logits
    torch.set_num_threads(1)
    protocol=read(run/'protocol.json');digest=base.digest(protocol)
    job=next(j for j in protocol['plan']['jobs'] if j['job_id']==job_id)
    folder=run/'runs'/job_id;marker=read(folder/'test/COMPLETE.json');binding=read(folder/'started.json')
    checkpoint=folder/'training'/f"epoch-{job['epochs']:03d}"/'checkpoint'
    test=base.test_loader(protocol,job['dataset'])
    try:
        audit=audit_test(folder/'test',checkpoint,test=test,
            expected_test_identity=protocol['data_preflight']['datasets'][job['dataset']]['splits']['test']['identity'],
            expected_protocol_digest=digest,expected_data_identity=binding['data_identity'],
            expected_training=marker['training'],evaluation_seeds=protocol['plan']['config']['evaluation_seeds'],
            device='cpu',portable=True)
    except ValueError as error:
        if str(error) != 'Portable prediction tolerance exceeded':
            raise
        audit = dict(status='numeric_tolerance_failed')
    models,_,_=restore_checkpoint(checkpoint,expected_protocol_digest=digest,
        expected_data_identity=binding['data_identity'],expected_training=marker['training'],device='cpu')
    with np.load(folder/'test/test.npz',allow_pickle=False) as saved:
        cpu=predict(models,test,saved['preferences'],marker['training']['batch_size'])
        current=metrics(cpu,saved['labels'],saved['sensitive'])
        original=read(folder/'test/test-metrics.json')
        old_pass=bool(np.allclose(cpu,saved['logits'],rtol=1e-5,atol=1e-6))
        comparison=compare_logits(cpu,saved['logits'])
        audit.update(prediction_comparison=comparison,threshold_class_changes=comparison['label_changes'])
        np.savez_compressed(output/(job_id+'.npz'),logits=cpu)
    deltas={k:abs(current[k]-original[k]) for k in ('mean_bce','test_hv')}
    # For this task-level requalification, require unchanged decisions as well.
    qualified=comparison['passed'] and audit['threshold_class_changes']==0 and max(deltas.values())<=1e-6
    write(output/(job_id+'.json'),dict(job=job,audit=audit,qualified=qualified,
        old_tolerance_pass=old_pass,metric_absolute_differences=deltas,
        original_metrics=original,cpu_metrics=current,source_predictions_sha256=sha(folder/'test/test.npz'),
        cpu_predictions_sha256=sha(output/(job_id+'.npz'))))

def main(args):
    from scripts.build_tabular_result_snapshot import build
    from scripts.tabular_final_statistics import summarize
    from libmoon.metrics.prediction import POLICY_ID,LOGIT_RTOL,LOGIT_ATOL
    args.output.mkdir(parents=True,exist_ok=False)
    # Validate original training/checkpoint/test identity receipts and metrics first.
    build(args.run,args.output/'original-snapshot')
    original_manifest=read(args.output/'original-snapshot/audit-receipt.json')
    write(args.output/'policy.json',dict(policy=POLICY_ID,rtol=LOGIT_RTOL,atol=LOGIT_ATOL,
        reference='original saved GPU logits',batch_size='original training batch size',
        task_gate='zero classification changes and absolute mean BCE / HV differences <= 1e-6',
        revision='Post-review harmonization applied to all 20 planned runs; not a preregistered rule',
        reason='One float32 logit comparison for product examples, tests and evaluation. Original thresholds differed.',
        score_source='Original GPU predictions; training, selection, and scores unchanged'))
    protocol=read(args.run/'protocol.json');cases=[]
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1')
    for job in protocol['plan']['jobs']:
        identifier=job['job_id']
        with (args.output/(identifier+'.log')).open('w',encoding='utf-8') as log:
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--run',str(args.run),
                '--output',str(args.output),'--job',identifier],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120)
        if p.returncode:raise RuntimeError(f'Case failed, retained log: {identifier}')
        cases.append(read(args.output/(identifier+'.json')))
        write(args.output/'progress.json',dict(completed=len(cases),planned=20))
        print('Checked',len(cases),'/20',flush=True)
    # Re-run original snapshot verification to detect accidental source-artifact changes.
    build(args.run,args.output/'original-snapshot-after')
    assert original_manifest==read(args.output/'original-snapshot-after/audit-receipt.json')
    records=[dict(dataset=c['job']['dataset'],scheme=c['job']['scheme'],seed=c['job']['seed'],
                  status='completed',test_metrics=c['original_metrics']) for c in cases if c['qualified']]
    write(args.output/'current-summary.json',summarize(records,protocol['plan']['config']))
    write(args.output/'revalidation.json',dict(policy=read(args.output/'policy.json'),cases=cases,
        qualified=sum(c['qualified'] for c in cases),original_tolerance_pass=sum(c['old_tolerance_pass'] for c in cases),
        all_original_artifacts_unchanged=True))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--job')
    a=p.parse_args();a.run=a.run.resolve();a.output=a.output.resolve()
    worker(a.run,a.output,a.job) if a.job else main(a)
