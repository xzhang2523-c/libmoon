"""Predict raw CSV rows from an exported bundle without training data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from libmoon.model.tabular_predictor import TabularPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prefs', type=Path, required=True, help='JSON array of two-objective simplex rows')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    predictor = TabularPredictor.load(args.bundle, device=args.device)
    preferences = json.loads(args.prefs.read_text(encoding='utf-8'))
    context = predictor.prediction_context(batch_size=args.batch_size)
    context.update(input_csv_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                   preferences_sha256=hashlib.sha256(args.prefs.read_bytes()).hexdigest(),
                   bundle_metadata_sha256=hashlib.sha256((args.bundle/'metadata.json').read_bytes()).hexdigest())
    result = predictor.predict(pd.read_csv(args.input), preferences, batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    unknown = result.pop('unknown_category_counts')
    with args.output.open('wb') as stream:
        np.savez(stream, **result, prefs=preferences,
                 prediction_context_json=json.dumps(context, allow_nan=False),
                 unknown_category_counts_json=json.dumps(unknown, allow_nan=False))
    print(json.dumps(dict(rows=len(result['row_positions']), preferences=len(preferences),
        device=args.device, unknown_category_counts=unknown, output=str(args.output))))


if __name__ == '__main__':
    main()
