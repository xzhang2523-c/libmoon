"""COMPAS retrospective cohort with explicit baseline or historical features."""
from functools import partial

import pandas as pd

from .tabular import TabularDataset, encode_features


BASELINE_FEATURES = ('age', 'c_charge_degree', 'race', 'age_cat', 'priors_count')
LEGACY_FEATURES = ('age', 'c_charge_degree', 'race', 'age_cat', 'score_text',
                   'priors_count', 'days_b_screening_arrest', 'decile_score',
                   'is_recid', 'length_of_stay')
COHORT_ID = 'libmoon_compas_legacy_filter_v1'


def cohort_mask(raw_data):
    """Keep the historical retrospective cohort identical across feature profiles.

    is_recid is used only for its missing-case sentinel here. Baseline predictors
    do not receive it. This is not a prospectively sampled deployment cohort.
    The historical pandas score_text != 'N/A' behavior is deliberately retained;
    pandas may parse missing scores as NaN. See COMPAS_FEATURE_AUDIT.md.
    """
    return (raw_data['days_b_screening_arrest'].between(-30, 30)
            & raw_data['is_recid'].ne(-1)
            & raw_data['c_charge_degree'].ne('O')
            & raw_data['score_text'].ne('N/A'))


def prepare_features(raw, feature_set='legacy'):
    """Construct predictors without applying retrospective cohort selection."""
    if feature_set not in ('baseline', 'legacy'):
        raise ValueError("feature_set must be 'baseline' or 'legacy'")
    data = raw.copy()
    if feature_set == 'legacy':
        data['length_of_stay'] = (
            pd.to_datetime(data['c_jail_out'], format='%Y-%m-%d %H:%M:%S')
            - pd.to_datetime(data['c_jail_in'], format='%Y-%m-%d %H:%M:%S')
        ).dt.days
    return data.loc[:, list(LEGACY_FEATURES if feature_set == 'legacy' else BASELINE_FEATURES)].copy()


def load_dataset(path, s_label, return_frame=False, feature_set='legacy'):
    """Load baseline predictors or the historical, outcome-containing feature set.

    legacy preserves the default for existing callers. New prediction experiments
    should explicitly select baseline. The cohort, label and split are unchanged.
    """
    if feature_set not in ('baseline', 'legacy'):
        raise ValueError("feature_set must be 'baseline' or 'legacy'")
    if s_label != 'sex':
        raise ValueError("COMPAS supports the binary sensitive attribute 'sex'; other group encodings need an explicit protocol")
    raw_data = pd.read_csv(path)
    data = raw_data.loc[cohort_mask(raw_data)].copy()
    sensitive = data['sex'].map({'Male': 0, 'Female': 1}).astype('int64').values
    labels = data['two_year_recid'].values
    frame = prepare_features(data, feature_set)
    if return_frame:
        return frame, labels, sensitive
    return encode_features(frame)[0], labels, sensitive


class Compas(TabularDataset):
    def __init__(self, split='train', sensible_attribute='sex', data_root=None, feature_set='legacy'):
        self.feature_set = feature_set
        self.cohort_id = COHORT_ID
        loader = partial(load_dataset, feature_set=feature_set)
        super().__init__('compas', loader, split, sensible_attribute, data_root)
