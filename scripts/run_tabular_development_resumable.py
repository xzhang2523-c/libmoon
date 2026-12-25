"""Explicit epoch-resume extension for the frozen development grid.

Only invoke when the former worker has exited. OS locks reject duplicate workers.
The original frozen sources are validated unchanged; this adapter has a separate
execution-policy amendment. Recorded algorithm failures are never retried.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
from unittest.mock import patch

from scripts import run_tabular_development as base
from scripts.run_tabular_development_shared_gpu import observe_shared_gpu
from scripts.tabular_trial_resume import resume_trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=base.DEFAULT)
    parser.add_argument('--reason', required=True, help='Observed interruption circumstances, including uncertainty')
    args = parser.parse_args()
    if not args.reason.strip():
        parser.error('A nonempty interruption reason is required')
    output = args.output.resolve()
    with base.execution_lock(output), base.execution_lock(base.ROOT/'benchmarks/formal-synthetic-evaluation'):
        protocol = base.validate(output)
        expected = {job['job_id']:job for job in protocol['jobs']}
        runs = output/'runs'
        folders = list(runs.iterdir()) if runs.exists() else []
        if any(not p.is_dir() or p.name not in expected for p in folders):
            raise ValueError('Unexpected run entry')
        incomplete = [p for p in folders if not (p/'result.json').exists()]
        if len(incomplete)>1:
            raise ValueError('Multiple incomplete trials require investigation')
        if any((p/name).exists() for p in incomplete for name in ('failure.json','error.log')):
            raise ValueError('Recorded algorithm failures require audit, not resume')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        archive = output/'execution-amendments'/stamp
        archive.mkdir(parents=True,exist_ok=False)
        for name in ('ACTIVE_RUN.json','STOPPED.json','SESSION.json'):
            if (output/name).exists():
                shutil.copy2(output/name,archive/name)
        extension_files = [Path(__file__),base.ROOT/'scripts/tabular_trial_resume.py',
                           base.ROOT/'scripts/tabular_resume_state.py',
                           base.ROOT/'scripts/run_tabular_development_shared_gpu.py']
        extension_hashes = {p.name:base.sha(p) for p in extension_files}
        for path in extension_files:
            shutil.copy2(path,archive/path.name)
        amendment = dict(created_at=base.now(),worker_pid=os.getpid(),reason=args.reason,
            authorization='User requested interruption recovery and epoch-boundary continuation.',
            base_protocol_digest=base.digest(protocol),extension_sha256=extension_hashes,
            policy='shared_gpu_epoch_boundary_resume',isolated_speed_evidence=False,
            timing='Interrupted total elapsed time remains unknown; segment times are separate.',
            terminal_sha256={p.parent.name:base.sha(p) for p in runs.glob('*/result.json')},
            resume_source=None)
        base.write_json(archive/'amendment.json',amendment)
        base.write_json(output/'EXECUTION_POLICY.json',dict(policy=amendment['policy'],
            amendment=str(archive.relative_to(output)),pid=os.getpid(),
            extension_sha256=extension_hashes,isolated_speed_evidence=False))
        original_trial = base.run_trial
        resume_source = None
        try:
            if incomplete:
                trial = incomplete[0]
                # Preserve every byte first; existing archive routine validates
                # path bounds, frozen runtime and terminal-result exclusion.
                base.recover_external(output,trial.name,args.reason)
                attempts = sorted((output/'interruptions'/trial.name).glob('attempt-*'))
                resume_source = attempts[-1]
                amendment['resume_source'] = str(resume_source.relative_to(output))
                base.write_json(archive/'amendment.json',amendment)
            def dispatch(*positional,**kwargs):
                if resume_source is not None and Path(kwargs['folder']).name==incomplete[0].name:
                    return resume_trial(*positional,**kwargs,source=resume_source,reason=args.reason)
                return original_trial(*positional,**kwargs)
            print(f'Epoch-resume amendment archived: {archive}',flush=True)
            with patch.object(base,'run_trial',dispatch),patch.object(base,'check_gpu',observe_shared_gpu):
                base.run(output)
        except BaseException as exc:
            base.write_json(output/'STOPPED.json',dict(time=base.now(),pid=os.getpid(),
                error_type=type(exc).__name__,error=str(exc)))
            active = base.read(output/'ACTIVE_RUN.json') if (output/'ACTIVE_RUN.json').exists() else {}
            base.write_json(output/'ACTIVE_RUN.json',dict(active,status='stopped',pid=os.getpid(),
                updated_at=base.now(),error=str(exc)))
            raise


if __name__=='__main__':
    main()
