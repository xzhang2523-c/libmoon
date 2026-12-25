"""Train LoRA-PSL, evaluate a held-out split, save and reload the model."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from libmoon.model.lora_model import MTLPSLLoRAModel
from libmoon.model.tabular_predictor import TabularPredictor
from libmoon.metrics import binary_fairness_report
from libmoon.metrics.prediction import assert_logits_close, POLICY_ID, LOGIT_RTOL, LOGIT_ATOL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['adult', 'credit', 'compass'], default='adult')
    parser.add_argument('--data-root', type=Path, required=True, help='Contains adult/adult.csv, etc.; compass uses compas/compas.csv')
    parser.add_argument('--output-dir', type=Path, default=Path('tabular-result'))
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--threshold', type=float, default=.5, help='Fixed probability threshold; never fitted on test data')
    parser.add_argument('--compas-features', choices=['baseline', 'legacy'],
                        help='COMPAS only; defaults to baseline for this example. Legacy contains outcome information.')
    parser.add_argument('--credit-features', choices=['baseline', 'legacy'],
                        help='Credit only; defaults to baseline without ID. Legacy preserves historical inputs.')
    args = parser.parse_args()
    if args.compas_features is not None and args.dataset != 'compass':
        parser.error('--compas-features is only valid with --dataset compass')
    if args.credit_features is not None and args.dataset != 'credit':
        parser.error('--credit-features is only valid with --dataset credit')
    compas_features = (args.compas_features or 'baseline') if args.dataset == 'compass' else None
    credit_features = (args.credit_features or 'baseline') if args.dataset == 'credit' else None
    if not 0 < args.threshold < 1:
        parser.error('--threshold must be strictly between 0 and 1')
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable in this PyTorch environment')
    torch.set_num_threads(1)
    torch.manual_seed(0); np.random.seed(0)
    model = MTLPSLLoRAModel(args.dataset, batch_size=128, data_root=args.data_root,
                          compas_features=compas_features, credit_features=credit_features).to(device)
    history = model.optimize(args.epochs)
    prefs = torch.tensor([[.2, .8], [.5, .5], [.8, .2]])
    validation = model.evaluate(prefs, split='val')
    test = model.evaluate(prefs, split='test')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'prefs.json').write_text(json.dumps(prefs.tolist()), encoding='utf-8')
    checkpoint = args.output_dir / 'model.pt'
    torch.save(model.state_dict(), checkpoint)
    bundle = model.save_bundle(args.output_dir / 'bundle', threshold=args.threshold)
    restored = TabularPredictor.load(bundle, device=device)
    directory = 'compas' if args.dataset == 'compass' else args.dataset
    csv_path = args.data_root / directory / f'{directory}.csv'
    raw = pd.read_csv(csv_path)
    np.savez(args.output_dir / 'objectives.npz', prefs=prefs.numpy(), val=validation, test=test, loss_history=history)
    fairness = {}
    for split in ('val', 'test'):
        prediction = model.predict(prefs, split=split)
        inputs = raw.iloc[prediction['row_indices']].loc[:, restored.metadata['raw_columns']]
        reloaded = restored.predict(inputs, prefs)
        assert_logits_close(reloaded['logits'], prediction['logits'], threshold=args.threshold)
        inputs.to_csv(args.output_dir / f'{split}-inputs.csv', index=False)
        np.savez(args.output_dir / f'{split}-predictions.npz', prefs=prefs.numpy(), **prediction)
        fairness[split] = [binary_fairness_report(logits, prediction['labels'], prediction['sensitive'], threshold=args.threshold)
                           for logits in prediction['logits']]
    assert [binary_fairness_report(logits, prediction['labels'], prediction['sensitive'], threshold=args.threshold)
            for logits in reloaded['logits']] == fairness['test']
    (args.output_dir / 'fairness.json').write_text(json.dumps(fairness, indent=2, allow_nan=False), encoding='utf-8')
    metadata = dict(dataset=args.dataset, seed=0, epochs=args.epochs,
                    reload_check=dict(scope='same_selected_device', policy=POLICY_ID, rtol=LOGIT_RTOL, atol=LOGIT_ATOL,
                                      batch_size=128),
                    reload_prediction_context=restored.prediction_context(batch_size=128),
                    device=device, torch_version=torch.__version__,
                    gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None,
                    train_rows=len(model.dataset), input_features=model.dataset.x.shape[1],
                    feature_names=model.dataset.feature_names.tolist(),
                    raw_feature_names=model.dataset.raw_feature_names,
                    compas_features=compas_features,
                    credit_features=credit_features,
                    cohort_id=getattr(model.dataset, 'cohort_id', None),
                    data_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                    preprocessing='train-only fit; split random_state=1; 70/10/20',
                    objective_names=['binary_cross_entropy', 'legacy_weighted_deo_surrogate'],
                    fairness_threshold=args.threshold, sensitive_encoding={'0': 'Male', '1': 'Female'},
                    positive_label={'adult': 'income >50K', 'credit': 'default.payment.next.month = 1',
                                    'compass': 'two_year_recid = 1'}[args.dataset],
                    fairness_definition='Absolute binary group rate gaps; equalized odds = max(TPR gap, FPR gap); undefined rates/gaps = null',
                    row_indices='Zero-based original CSV data-row positions, before filtering; excludes header',
                    reconstruction='Load bundle with TabularPredictor; prediction needs only raw predictor columns. Original CSV is needed only to reconstruct training/evaluation splits.',
                    bundle='bundle', prediction_inputs='val-inputs.csv and test-inputs.csv preserve saved prediction row order')
    (args.output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(dict(metadata, val=validation.tolist(), test=test.tolist(), reload_matches=True), indent=2))


if __name__ == '__main__':
    main()
