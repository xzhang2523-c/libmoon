"""Offline, read-only value/order audit against hash-pinned UCI source archives."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

from prepare_tabular_sources import ARTIFACTS, ADULT_COLUMNS, XLRD_SHA


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cache = root / 'reports/data-provenance'
    sources = {}
    for name, (url, expected) in ARTIFACTS.items():
        actual = digest(cache / name)
        if actual != expected:
            raise ValueError(f'Source archive hash mismatch: {name}')
        sources[name] = dict(url=url, sha256=actual)
    wheel = cache / 'xlrd-2.0.2-py2.py3-none-any.whl'
    if digest(wheel) != XLRD_SHA:
        raise ValueError('Reader wheel hash mismatch')
    sys.path.insert(0, str(wheel))
    with zipfile.ZipFile(cache / 'adult.zip') as archive:
        train = pd.read_csv(io.BytesIO(archive.read('adult.data')), names=ADULT_COLUMNS,
                            skipinitialspace=True, dtype=str, keep_default_na=False)
        test = pd.read_csv(io.BytesIO(archive.read('adult.test')), names=ADULT_COLUMNS,
                           skipinitialspace=True, skiprows=1, dtype=str, keep_default_na=False)
        test['income'] = test['income'].str.removesuffix('.')
        adult = pd.concat([test, train], ignore_index=True)
    with zipfile.ZipFile(cache / 'credit.zip') as archive:
        credit = pd.read_excel(io.BytesIO(archive.read('default of credit card clients.xls')),
                               header=1, engine='xlrd')
        credit = credit.rename(columns={'default payment next month': 'default.payment.next.month'})
    results = {}
    for name, reconstructed in [('adult', adult), ('credit', credit)]:
        path = root / f'libmoon/problem/mtl/mtl_data/{name}/{name}.csv'
        before = digest(path)
        local = pd.read_csv(path, dtype=str, keep_default_na=False) if name == 'adult' else pd.read_csv(path)
        if list(local.columns) != list(reconstructed.columns) or local.shape != reconstructed.shape:
            raise ValueError(f'{name}: schema or shape mismatch')
        mismatch = int(np.count_nonzero(local.to_numpy() != reconstructed.to_numpy()))
        if mismatch:
            raise ValueError(f'{name}: {mismatch} differing cells')
        if digest(path) != before:
            raise ValueError(f'{name}: bundled data changed during audit')
        results[name] = dict(rows=len(local), columns=len(local.columns),
                             compared_cells=int(local.size), mismatched_cells=mismatch,
                             values_and_row_order_equal=True, bundled_sha256=before,
                             normalization=('test before train; strip delimiter whitespace; skip test comment; '
                                            'remove test-label terminal period; map column names'
                                            if name == 'adult' else
                                            'XLS second row as header; rename target column; compare numeric values'),
                             byte_identity_claim=False)
    report = dict(source_archives=sources, datasets=results, script_sha256=digest(Path(__file__)),
                  xlrd_wheel_sha256=XLRD_SHA, scope='Raw values, column order, and row order; no training or inference',
                  source_acquisition='Previously cached official UCI archives; pinned hashes verified offline')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
