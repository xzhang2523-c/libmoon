"""Deterministic 70/10/20 splits with preprocessing fitted on training rows only."""
from pathlib import Path
import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_indices(n):
    trainval, test = train_test_split(np.arange(n), test_size=.2, random_state=1)
    train, val = train_test_split(trainval, test_size=.125, random_state=1)
    return dict(train=train, val=val, test=test)


def encode_features(frame):
    indices = split_indices(len(frame))
    categorical = list(frame.select_dtypes(include=['object', 'category', 'string']).columns)
    numeric = [c for c in frame.columns if c not in categorical]
    encoder = ColumnTransformer([
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical),
        ('numeric', 'passthrough', numeric),
    ], sparse_threshold=0)
    preprocessor = make_pipeline(encoder, StandardScaler())
    preprocessor.fit(frame.iloc[indices['train']])
    return preprocessor.transform(frame), preprocessor, indices


class TabularDataset(torch.utils.data.Dataset):
    def __init__(self, name, loader, split, sensible_attribute, data_root=None):
        if split not in ('train', 'val', 'test'):
            raise ValueError("split must be train, val, or test")
        root = Path(data_root) if data_root is not None else Path(__file__).resolve().parents[1] / 'mtl_data'
        path = root / name / f'{name}.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Dataset missing: {path}. Pass data_root containing {name}/{name}.csv")
        frame, labels, sensitive = loader(path, sensible_attribute, return_frame=True)
        self.raw_feature_names = list(frame.columns)
        features, self.preprocessor, indices = encode_features(frame)
        chosen = indices[split]
        self.split = split
        self.row_indices = frame.index.to_numpy()[chosen]
        self.feature_names = self.preprocessor.get_feature_names_out()
        self.x = torch.as_tensor(features[chosen], dtype=torch.float32)
        self.y = torch.as_tensor(np.asarray(labels, dtype=np.int64)[chosen])
        self.s = torch.as_tensor(np.asarray(sensitive, dtype=np.int64)[chosen])
        self.s1 = self.s  # Adult's historical attribute
        if not torch.isfinite(self.x).all():
            raise ValueError("Dataset contains nonfinite features")
        if not set(self.s.tolist()).issubset({0, 1}):
            raise ValueError("The fairness objectives require a binary sensitive attribute")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return dict(data=self.x[index], labels=self.y[index], sensible_attribute=self.s[index])

    def task_names(self):
        return None
