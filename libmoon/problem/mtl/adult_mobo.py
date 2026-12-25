"""Real-data Adult hyperparameter search with accuracy and demographic parity.

Features and preprocessing are fitted on the training split only. Candidate
models are scored on a fixed validation split; the held-out split is not used
by the oracle. All methods may share the same observed initial design.
"""
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from libmoon.problem.mtl.loaders.adult_loader import prepare_features


class AdultFairnessHPO:
    """Minimize validation error and the absolute selection-rate gap.

    Input is a unit-cube row: log10 regularization C in [-3,2], log10
    positive-class weight in [-.4,.4], and a global threshold in [.2,.8].
    Each evaluation trains one deterministic CPU logistic regression model.
    The sensitive gender column is used for evaluation and stratification,
    not as a model input. The return vector is [error, parity_gap].
    """
    identity = 'adult.income_error_demographic_parity.logistic_hpo.v1'
    bounds = np.array([[0., 0., 0.], [1., 1., 1.]])
    reference = np.array([1.01, 1.01])

    def __init__(self, data_path, *, split_seed=20261104):
        self.data_path = Path(data_path)
        raw = pd.read_csv(self.data_path)
        if not {'income', 'gender'}.issubset(raw.columns):
            raise ValueError('Adult data must contain income and gender')
        labels = raw['income'].map({'<=50K': 0, '>50K': 1})
        groups = raw['gender'].map({'Male': 0, 'Female': 1})
        if labels.isna().any() or groups.isna().any():
            raise ValueError('Unknown Adult label or sensitive group')
        labels = labels.to_numpy(dtype=np.int64)
        groups = groups.to_numpy(dtype=np.int64)
        ids = np.arange(len(raw))
        strata = labels * 2 + groups
        train, other = train_test_split(ids, test_size=.30, random_state=split_seed,
                                        stratify=strata)
        valid, test = train_test_split(other, test_size=.50, random_state=split_seed + 1,
                                       stratify=strata[other])
        self.train_indices, self.validation_indices, self.heldout_indices = train, valid, test
        frame = prepare_features(raw, s_label='gender')
        numeric = list(frame.select_dtypes(include=['number']).columns)
        categorical = [c for c in frame.columns if c not in numeric]
        transformer = ColumnTransformer([
            ('numeric', StandardScaler(), numeric),
            ('categorical', OneHotEncoder(handle_unknown='ignore'), categorical),
        ], sparse_threshold=1.)
        self.train_x = transformer.fit_transform(frame.iloc[train])
        self.validation_x = transformer.transform(frame.iloc[valid])
        self.train_y = labels[train]
        self.validation_y = labels[valid]
        self.validation_group = groups[valid]
        if len(np.unique(self.validation_group)) != 2:
            raise ValueError('Both groups must occur in the validation split')
        self.metadata = dict(identity=self.identity, split_seed=split_seed,
            rows=len(raw), training_rows=len(train), validation_rows=len(valid),
            heldout_rows=len(test), feature_count=int(self.train_x.shape[1]),
            objective_names=['classification_error', 'demographic_parity_difference'],
            sensitive_group='gender', sensitive_feature_included=False,
            oracle_data='fixed validation split', heldout_evaluated=False,
            preprocessing='fit on training rows only', model='sklearn liblinear logistic regression',
            reference=self.reference.tolist())
        self.last_details = []

    def evaluate(self, candidates):
        values = np.asarray(candidates, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
            raise ValueError('Adult HPO candidates must be finite N x 3')
        if (values < 0).any() or (values > 1).any():
            raise ValueError('Adult HPO candidates must lie in the unit cube')
        output, details = [], []
        for row in values:
            c = 10. ** (-3. + 5. * float(row[0]))
            positive_weight = 10. ** (-.4 + .8 * float(row[1]))
            threshold = .2 + .6 * float(row[2])
            model = LogisticRegression(C=c, class_weight={0: 1., 1: positive_weight},
                                       solver='liblinear', max_iter=1000, random_state=0)
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(self.train_x, self.train_y)
            predicted = model.decision_function(self.validation_x) >= logit(threshold)
            error = float(np.mean(predicted != self.validation_y))
            rates = [float(predicted[self.validation_group == group].mean()) for group in (0, 1)]
            gap = abs(rates[0] - rates[1])
            output.append([error, gap])
            details.append(dict(candidate=row.tolist(), C=c, positive_class_weight=positive_weight,
                threshold=threshold, error=error, selection_rates=rates, fairness_gap=gap,
                fit_iterations=int(model.n_iter_.max()),
                convergence_warning=any(issubclass(w.category, ConvergenceWarning) for w in seen),
                model_seconds=time.perf_counter()-start))
        self.last_details = details
        return np.asarray(output, dtype=np.float64)
