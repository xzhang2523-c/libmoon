"""Archive a verified external interruption without repeating completed final stages."""
import argparse
from pathlib import Path

from scripts.benchmark_vlmop1 import write_json
from scripts.prepare_formal_evaluation import digest
from scripts.run_formal_evaluation import execution_lock, now
from scripts.run_tabular_development import ROOT, read, sha
from scripts.run_tabular_evaluation import DEFAULT, validate


def recover_stage(output, job_id, stage, reason):
    """Caller holds final-root and shared GPU locks; acquire the job lock too."""
    if stage not in {'training', 'test'} or not reason.strip():
        raise ValueError('A named stage and verified external-cause evidence are required')
    output=Path(output).resolve();protocol=validate(output)
    jobs=[job for job in protocol['plan']['jobs'] if job['job_id']==job_id]
    if len(jobs)!=1 or jobs[0]['status']!='planned_not_executed':
        raise ValueError('Known executable final job required')
    folder=(output/'runs'/job_id).resolve()
    if not folder.is_relative_to(output) or not folder.is_dir():
        raise ValueError('Existing contained final trial directory required')
    with execution_lock(folder):
        if (folder/'result.json').exists():
            raise ValueError('Terminal final trials cannot be retried')
        started=read(folder/'started.json')
        expected=dict(job_id=job_id,protocol_digest=digest(protocol),plan_digest=protocol['plan']['preparation_digest'])
        if any(started.get(k)!=v for k,v in expected.items()):
            raise ValueError('Interrupted trial identity mismatch')
        source=(folder/stage).resolve()
        if not source.is_relative_to(folder) or not source.is_dir():
            raise ValueError('Existing contained interrupted stage required')
        marker='result.json' if stage=='training' else 'COMPLETE.json'
        if (source/marker).exists():
            raise ValueError('Committed stages must be reused or investigated, never retried by this command')
        if stage=='training' and any((folder/name).exists() for name in ['training-audit.json','test','test-audit.json','cpu-test-replay.json']):
            raise ValueError('Downstream evidence exists after apparently unfinished training')
        if stage=='test':
            trained=read(folder/'training/result.json');audited=read(folder/'training-audit.json')
            if trained['status']!='completed' or not audited['audit']['full_trajectory_verified'] or audited['binding']['training_result_sha256']!=sha(folder/'training/result.json'):
                raise ValueError('Test recovery requires preserved completed verified training')
            if any((folder/name).exists() for name in ['test-audit.json','cpu-test-replay.json']):
                raise ValueError('Downstream scoring audits require investigation')
        archive_root=(output/'interruptions'/job_id/stage).resolve()
        if not archive_root.is_relative_to(output):raise ValueError('Archive escapes evaluation root')
        archive_root.mkdir(parents=True,exist_ok=True)
        attempts=sorted(archive_root.glob('attempt-*'))
        if [p.name for p in attempts]!=[f'attempt-{i:03d}' for i in range(1,len(attempts)+1)]:
            raise ValueError('Interrupted attempt ledger sequence differs')
        attempt=len(attempts)+1;target=(archive_root/f'attempt-{attempt:03d}').resolve()
        if not target.is_relative_to(output) or target.exists():raise ValueError('Unsafe archive destination')
        ledger=source/'external-interruption.json'
        if ledger.exists():raise ValueError('Pending recovery ledger already exists; investigate move state')
        original={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}
        if any(not p.resolve().is_relative_to(source) for p in source.rglob('*')):
            raise ValueError('Stage contains a path outside its root')
        entry=dict(expected,stage=stage,reason=reason,archived_at=now(),stage_attempt=attempt,next_stage_attempt=attempt+1,
                   available_files_sha256=original,unrecorded_interrupted_work='unknown',
                   policy='docs/EXTERNAL_INTERRUPTION_POLICY.md',completed_training_preserved=stage=='test')
        # Ledger and stage evidence move together. No recursive deletion is used.
        write_json(ledger,entry)
        source.rename(target)
        return dict(archive=str(target),**entry)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--job-id',required=True)
    parser.add_argument('--stage',choices=['training','test'],required=True)
    parser.add_argument('--reason',required=True,help='Specific verified external cause and evidence; never performance-based')
    args=parser.parse_args()
    with execution_lock(ROOT/'benchmarks/formal-synthetic-evaluation'),execution_lock(args.output):
        print(recover_stage(args.output,args.job_id,args.stage,args.reason))
