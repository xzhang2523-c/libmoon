"""Audit the supplied COMPAS CSV without training or changing its contents.

This reconstructs the historical cohort independently of the library loader.
Dates are compared by calendar day because screening timestamps have day precision.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def audit(path):
    raw = pd.read_csv(path)
    cohort = raw[(raw['days_b_screening_arrest'] <= 30)
                 & (raw['days_b_screening_arrest'] >= -30)
                 & (raw['is_recid'] != -1)
                 & (raw['c_charge_degree'] != 'O')
                 & (raw['score_text'] != 'N/A')].copy()
    screen = pd.to_datetime(cohort['compas_screening_date'], errors='coerce').dt.normalize()
    release = pd.to_datetime(cohort['c_jail_out'], errors='coerce').dt.normalize()
    reoffense = pd.to_datetime(cohort['r_offense_date'], errors='coerce').dt.normalize()
    agreement = int(cohort['is_recid'].eq(cohort['two_year_recid']).sum())
    return dict(
        csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        raw_rows=len(raw), filtered_rows=len(cohort),
        cohort_id='libmoon_compas_legacy_filter_v1',
        is_recid_by_target=[dict(is_recid=flag, two_year_recid=target,
                                count=int(((cohort.is_recid == flag) & (cohort.two_year_recid == target)).sum()))
                           for flag in (0, 1) for target in (0, 1)],
        direct_outcome_copy=dict(matches=agreement, total=len(cohort),
                                fraction=agreement / len(cohort) if len(cohort) else None,
                                interpretation='Data-leakage diagnostic; not a trained predictive baseline'),
        release_timing=dict(known=int((screen.notna() & release.notna()).sum()),
                            later_calendar_day=int(release.gt(screen).sum()),
                            same_calendar_day=int(release.eq(screen).sum()),
                            interpretation='Same-day ordering is unknown from date-only screening'),
        reoffense_timing=dict(known=int((screen.notna() & reoffense.notna()).sum()),
                              later_calendar_day=int(reoffense.gt(screen).sum())),
        missing_score_text_retained=int(cohort.score_text.isna().sum()),
        scope='Retrospective supplied cohort only; does not establish deployment validity or prior paper execution paths')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('compas-audit.json'))
    args = parser.parse_args()
    result = audit(args.csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
