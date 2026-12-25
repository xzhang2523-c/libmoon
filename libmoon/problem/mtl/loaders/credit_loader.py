from .tabular import TabularDataset, encode_features
import torch
import os
import pandas as pd
from functools import partial

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



def prepare_features(raw, s_label='SEX', feature_set='legacy'):
    """Apply the training feature types without requiring outcomes or groups."""
    if feature_set not in ('baseline', 'legacy'):
        raise ValueError('Credit feature_set must be baseline or legacy')
    data = raw.copy()

    # convert categorical columns
    to_categorical = [
        'EDUCATION', 'MARRIAGE', 'PAY_0', 'PAY_2', 
        'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6'
    ]
    for column in to_categorical:
        data[column] = data[column].astype('category')

    if 'SEX' in data:
        data.SEX = data.SEX.replace({1: 0, 2: 1})
    excluded = ['default.payment.next.month', s_label]
    if feature_set == 'baseline':
        excluded.append('ID')
    return data.drop(excluded, axis=1, errors='ignore')


def load_dataset(path, s_label, return_frame=False, feature_set='legacy'):
    data = pd.read_csv(path)
    frame = prepare_features(data, s_label, feature_set)
    sensitive = data[s_label].replace({1: 0, 2: 1}).values if s_label == 'SEX' else data[s_label].values
    y = data['default.payment.next.month'].values
    if return_frame:
        return frame, y, sensitive
    return encode_features(frame)[0], y, sensitive


class Credit(TabularDataset):
    """baseline excludes the UCI identifier; legacy preserves existing input columns."""
    def __init__(self, split='train', sensible_attribute='SEX', data_root=None, feature_set='legacy'):
        self.feature_set = feature_set
        loader = partial(load_dataset, feature_set=feature_set)
        super().__init__('credit', loader, split, sensible_attribute, data_root)
