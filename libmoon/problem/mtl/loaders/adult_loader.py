from .tabular import TabularDataset, encode_features
import os
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils import data
from libmoon.util.constant import root_name




def prepare_features(raw, s_label='gender'):
    """Deterministic raw feature cleanup, also used for unlabelled prediction."""
    data = raw.copy()
    # Preprocessing taken from https://www.kaggle.com/islomjon/income-prediction-with-ensembles-of-decision-trees
    # replace missing values with majority class
    data['workclass'] = data['workclass'].replace('?','Private')
    data['occupation'] = data['occupation'].replace('?','Prof-specialty')
    data['native-country'] = data['native-country'].replace('?','United-States')

    # education category
    data.education = data.education.replace(['Preschool','1st-4th','5th-6th','7th-8th','9th','10th','11th','12th'],'left')
    data.education = data.education.replace('HS-grad','school')
    data.education = data.education.replace(['Assoc-voc','Assoc-acdm','Prof-school','Some-college'],'higher')
    data.education = data.education.replace('Bachelors','undergrad')
    data.education = data.education.replace('Masters','grad')
    data.education = data.education.replace('Doctorate','doc')

    # marital status
    data['marital-status'] = data['marital-status'].replace(['Married-civ-spouse','Married-AF-spouse'],'married')
    data['marital-status'] = data['marital-status'].replace(['Never-married','Divorced','Separated','Widowed', 'Married-spouse-absent'], 'not-married')

    if 'gender' in data:
        data.gender = data.gender.map({'Male': 0, 'Female': 1}).astype('int64')
    return data.drop(['income', s_label], axis=1, errors='ignore')


def load_dataset(path, s_label, return_frame=False):
    data = pd.read_csv(path)
    data.income = data.income.map({'<=50K': 0, '>50K': 1}).astype('int64')
    sensitive = (data['gender'].map({'Male': 0, 'Female': 1}).astype('int64').values
                 if s_label == 'gender' else data[s_label].values)
    
    # mtldata.race = mtldata.race.replace('White', 0)
    # mtldata.race = mtldata.race.replace('Black', 1)
    # mtldata.race = mtldata.race.astype(int)

    frame = prepare_features(data, s_label)
    y = data['income'].values
    if return_frame:
        return frame, y, sensitive
    return encode_features(frame)[0], y, sensitive


class Adult(TabularDataset):
    def __init__(self, split='train', sensible_attribute='gender', data_root=None):
        super().__init__('adult', load_dataset, split, sensible_attribute, data_root)
