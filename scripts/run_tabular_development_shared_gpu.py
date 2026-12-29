"""Explicit execution-policy amendment: shared GPU quality runs, never speed evidence.

The original frozen runner and its validations remain intact. This entry point
replaces only its GPU exclusivity callback, archives this extension, and records
the policy amendment before invoking the original training/audit dispatcher.
"""
import argparse
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from scripts import run_tabular_development as base


def observe_shared_gpu(output):
    observations = []
    competitors = [pid for pid in base.cuda_processes(observations) if pid != os.getpid()]
    observation = dict(observations[0], execution_policy='shared_gpu_quality_only',
                       other_process_count=len(competitors), isolated_speed_evidence=False)
    with (output / 'gpu-observations.jsonl').open('a', encoding='utf-8') as handle:
        import json
        handle.write(json.dumps(observation) + '\n')
    if competitors:
        print(f'Shared GPU allowed; observed other processes: {len(competitors)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=base.DEFAULT)
    args = parser.parse_args()
    output = args.output.resolve()
    with base.execution_lock(output), base.execution_lock(base.ROOT / 'benchmarks/formal-synthetic-evaluation'):
        protocol = base.validate(output)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        archive = output / 'execution-amendments' / stamp
        archive.mkdir(parents=True, exist_ok=False)
        source = Path(__file__).resolve()
        shutil.copy2(source, archive / source.name)
        for name in ('ACTIVE_RUN.json', 'STOPPED.json', 'SESSION.json'):
            if (output / name).exists():
                shutil.copy2(output / name, archive / name)
        base.write_json(archive / 'amendment.json', dict(
            created_at=base.now(), worker_pid=os.getpid(),
            authorization='User explicitly requested trying concurrent GPU use.',
            base_protocol_digest=base.digest(protocol),
            extension_sha256=base.sha(source),
            change='GPU process presence is recorded but does not reject quality execution.',
            scope='This invocation and jobs it executes; base protocol alone is not the complete execution identity.',
            preserved='Frozen source validation, runtime, data, seeds, budgets, locks, full trajectory audit and selection.',
            timing_role='Shared GPU elapsed time must not be used as isolated speed evidence.',
            existing_terminal_sha256={p.parent.name: base.sha(p) for p in sorted((output / 'runs').glob('*/result.json'))}))
        base.write_json(output / 'EXECUTION_POLICY.json', dict(
            policy='shared_gpu_quality_only', amendment=str(archive.relative_to(output)),
            extension_sha256=base.sha(source), pid=os.getpid(), isolated_speed_evidence=False))
        print(f'Execution amendment archived: {archive}', flush=True)
        try:
            with patch.object(base, 'check_gpu', observe_shared_gpu):
                base.run(output)
        except BaseException as exc:
            base.write_json(output / 'STOPPED.json', dict(time=base.now(), pid=os.getpid(),
                            error_type=type(exc).__name__, error=str(exc)))
            active = base.read(output / 'ACTIVE_RUN.json') if (output / 'ACTIVE_RUN.json').exists() else {}
            base.write_json(output / 'ACTIVE_RUN.json', dict(active, status='stopped',
                            updated_at=base.now(), error=str(exc)))
            raise


if __name__ == '__main__':
    main()
