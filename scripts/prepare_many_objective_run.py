"""Freeze a new run directory without modifying previous evidence."""
from pathlib import Path
import json
import shutil
import hashlib

ROOT = Path(__file__).resolve().parents[1]
out = ROOT/'benchmarks/many-objective-evaluation-20260929'
out.mkdir(exist_ok=False)
for directory in ('libmoon', 'scripts'):
    for source in (ROOT/directory).rglob('*'):
        if source.is_file() and source.suffix in ('.py', '.json') and '__pycache__' not in source.parts:
            target = out/'source'/source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
p = json.loads((ROOT/'docs/many_objective_protocol.json').read_text())
for ref in p['reference_fronts'].values():
    source = ROOT/ref['path']
    target = out/'references'/source.name
    target.parent.mkdir(exist_ok=True)
    shutil.copy2(source, target)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == ref['sha256']
    ref['path'] = target.relative_to(out).as_posix()
p.update(status='frozen_pending_calibration', execution_ready=False)
p['execution'] = dict(queue_order='task, method, learning rate, seed; no result-dependent reorder',
                      calibration='DTLZ2 m=3,5, six methods, seed 900, 20 updates, rate .003',
                      launch_gate='CALIBRATION.json status completed required', automatic_restart=False,
                      objective_oracle_tolerance=dict(rtol=2e-8, atol=2e-9),
                      exact_optimizer_resume=False)
(out/'protocol.json').write_text(json.dumps(p, indent=2)+'\n', encoding='utf-8')
manifest = {f.relative_to(out).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in out.rglob('*') if f.is_file()}
(out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
print(out)
