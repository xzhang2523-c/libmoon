"""Read-only diagnostic of the first committed epoch of the frozen Adult bank."""
import hashlib
import json
from pathlib import Path

from scripts.audit_tabular_training import audit_trace
from scripts.prepare_formal_evaluation import digest
from scripts.run_tabular_development import load_data
from scripts.tabular_checkpoint import dataset_identity, restore_checkpoint
from scripts.tabular_training import parameter_digest


def main():
    root = Path(__file__).resolve().parents[1]
    run_root = root / 'benchmarks/formal-tabular-development'
    protocol = json.loads((run_root / 'protocol.json').read_text())
    job = next(j for j in protocol['jobs'] if j['dataset'] == 'adult'
               and j['scheme'] == 'independent_fixed_preference_bank'
               and j['seed'] == 10 and j['learning_rate'] == .0003)
    folder = run_root / 'runs' / job['job_id'] / 'epoch-001'
    assert (folder / 'record.json').is_file(), 'Epoch is not committed'
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()}
    train, validation = load_data(protocol, 'adult')
    config = protocol['config']
    preferences = [[p, 1 - p] for p in config['preference_first_coordinates']]
    expected = dict(seed=10, epoch_completed=1, batch_size=config['batch_size'],
                    scheme=job['scheme'], preferences=preferences, learning_rate=.0003)
    models, optimizers, _ = restore_checkpoint(folder / 'checkpoint',
        expected_protocol_digest=digest(protocol),
        expected_data_identity=dict(train=dataset_identity(train), val=dataset_identity(validation)),
        expected_training=expected, device='cpu')
    audits = []
    for index, (preference, optimizer) in enumerate(zip(preferences, optimizers)):
        audit = audit_trace(folder / f'train-{index:02d}.npz', row_indices=train.row_indices,
                            seed=10, epoch=0, batch_size=config['batch_size'], fixed_preference=preference)
        steps = {int(state['step']) for state in optimizer.state.values()}
        assert steps == {audit['completed_optimizer_updates']}
        audits.append(dict(model=index, preference=preference, **audit))
    distinct = len({parameter_digest(model) for model in models})
    assert len(models) == len(preferences) == 11 and distinct == 11
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in before.items())
    output = root / 'docs/validation/first-bank-epoch'
    output.mkdir(parents=True, exist_ok=True)
    report = dict(job=job, epoch=1, model_count=len(models), distinct_parameter_states=distinct,
                  optimizer_updates=sum(a['completed_optimizer_updates'] for a in audits),
                  training_examples=sum(a['completed_training_examples'] for a in audits),
                  models=audits, source_artifacts={str(p.relative_to(root)): h for p,h in before.items()},
                  scope='Checkpoint/trace contract only; not full gradient replay or final trial audit')
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('models','source_artifacts')}, indent=2))


if __name__ == '__main__':
    main()
