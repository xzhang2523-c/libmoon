"""Extrapolate the declared development budget from completed real calibration.

Estimates are planning quantities, not measured full-grid costs or confidence
intervals. Calibrated trials already include all eleven bank members.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def estimate(design, records):
    datasets=[d['id'] for d in design['datasets']];schemes=design['schemes']
    seeds=design['development_seeds'];rates=design['learning_rates'];budget=design['max_development_epochs']
    for values in (datasets,schemes,seeds,rates):
        if not values or len(values)!=len(set(values)):raise ValueError('Unique nonempty development axes required')
    if type(budget) is not int or budget<1:raise ValueError('Positive epoch budget required')
    if set(seeds)&set(design['evaluation_seeds']):raise ValueError('Development/evaluation seeds overlap')
    expected={(d,s) for d in datasets for s in schemes};indexed={}
    for record in records:
        key=record['dataset'],record['scheme']
        if key not in expected or key in indexed:raise ValueError('Unexpected or duplicate calibration cell')
        if record['audit']['status']!='completed_evidence_validated' or record['audit']['objective_and_optimizer_trajectory_verified'] is not True:
            raise ValueError('Successful complete trajectory audit required')
        epochs=record['epochs'];models=1 if key[1]=='preference_conditioned' else len(design['preference_first_coordinates']) if key[1]=='independent_fixed_preference_bank' else None
        if type(epochs) is not int or epochs<2 or record['model_count']!=models:raise ValueError('Calibration epoch/model count mismatch')
        for value in (record['wall_seconds'],record['audit_seconds']):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:raise ValueError('Finite positive measured durations required')
        disk=record['storage'];epoch_bytes=disk['epoch_bytes']
        if set(epoch_bytes)!={f'epoch-{e:03d}' for e in range(1,epochs+1)}:raise ValueError('Calibration storage epoch coverage mismatch')
        sizes=[disk['total_bytes'],disk['initial_checkpoint_bytes'],*epoch_bytes.values()]
        if any(type(v) is not int or v<0 for v in sizes):raise ValueError('Nonnegative integer byte counts required')
        overhead=disk['total_bytes']-disk['initial_checkpoint_bytes']-sum(epoch_bytes.values())
        if overhead<0:raise ValueError('Storage components exceed total')
        repetitions=len(seeds)*len(rates)
        indexed[key]=dict(dataset=key[0],scheme=key[1],development_trials=repetitions,
                          models_per_trial=models,individual_model_trainings=repetitions*models,
                          epochs_per_trial=budget,calibration_epochs=epochs,
                          measured_calibration_run_seconds=record['wall_seconds'],
                          measured_calibration_audit_seconds=record['audit_seconds'],
                          estimated_development_run_seconds=record['wall_seconds']/epochs*budget*repetitions,
                          estimated_development_audit_seconds=record['audit_seconds']/epochs*budget*repetitions,
                          estimated_development_storage_bytes=(disk['initial_checkpoint_bytes']+overhead+max(epoch_bytes.values())*budget)*repetitions)
    if set(indexed)!=expected:raise ValueError('Four-cell real calibration incomplete')
    cells=[indexed[d,s] for d in datasets for s in schemes]
    run=sum(c['estimated_development_run_seconds'] for c in cells)
    audit=sum(c['estimated_development_audit_seconds'] for c in cells)
    return dict(status='planning_estimate_not_measured_full_grid',cells=cells,
                development_trials=sum(c['development_trials'] for c in cells),
                individual_model_trainings=sum(c['individual_model_trainings'] for c in cells),
                estimated_serial_run_seconds=run,estimated_serial_full_audit_seconds=audit,
                estimated_serial_total_seconds=run+audit,
                estimated_storage_bytes=sum(c['estimated_development_storage_bytes'] for c in cells),
                assumptions=['Serial execution, all planned trials finish all development epochs.',
                             'Short calibration wall/audit times scale linearly; setup is also scaled, not separately amortized.',
                             'Every epoch checkpoint and trace retained; use largest observed epoch bytes per cell.',
                             'Seed/learning-rate dependent variation, thermal drift and repeated checkpoint rescans are unmeasured.',
                             'No repeated timings, confidence intervals, guaranteed upper bound or final-evaluation estimate.'])


def report(calibration, output):
    calibration=Path(calibration);output=Path(output)
    if not (calibration/'summary.json').is_file():raise ValueError('Real calibration not completed; no budget numbers emitted')
    summary=json.loads((calibration/'summary.json').read_text())
    if summary['status']!='calibration_completed':raise ValueError('Calibration not successful')
    manifest=json.loads((calibration/'manifest-sha256.json').read_text())
    actual={p.relative_to(calibration).as_posix() for p in calibration.rglob('*') if p.is_file() and p.name!='manifest-sha256.json'}
    if actual!=set(manifest):raise ValueError('Calibration artifact inventory changed')
    base=calibration.resolve()
    for name,sha in manifest.items():
        path=(base/name).resolve()
        if not path.is_relative_to(base) or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError('Calibration artifact checksum mismatch')
    protocol=json.loads((calibration/'protocol.json').read_text())
    design_path=ROOT/'docs/evaluation_protocol.json'
    if hashlib.sha256(design_path.read_bytes()).hexdigest()!=protocol['source_sha256']['docs/evaluation_protocol.json']:
        raise ValueError('Development design differs from calibrated configuration')
    design=json.loads(design_path.read_text())['tabular']
    result=estimate(design,summary['results'])
    result['calibration_manifest_sha256']=hashlib.sha256((calibration/'manifest-sha256.json').read_bytes()).hexdigest()
    result['evidence_scope']='Integrity-checked calibration reports; this budget transformation does not independently replay their experiments.'
    if output.exists():raise FileExistsError('Use a new budget output')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration',type=Path,default=ROOT/'reports/tabular-real-cost-calibration')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/tabular-development-budget.json')
    args=parser.parse_args();print(json.dumps(report(args.calibration,args.output),indent=2))
