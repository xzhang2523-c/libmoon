"""Portable tabular LoRA inference: JSON preprocessing and tensor-only weights."""
import hashlib
import json
from numbers import Real
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch

from libmoon.model.lora_model import TabularLoRANetwork
from libmoon.problem.mtl.loaders import adult_loader, credit_loader, compas_loader


def _threshold(value):
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError('threshold must be strictly between 0 and 1')
    return float(value)


def _preprocessor_state(dataset):
    encoder, scaler = [step[1] for step in dataset.preprocessor.steps]
    categorical = list(encoder.transformers_[0][2])
    numeric = list(encoder.transformers_[1][2])
    categories = encoder.named_transformers_['categorical'].categories_ if categorical else []
    state = dict(feature_names=list(dataset.raw_feature_names), numeric=numeric,
        categorical=[dict(name=name, values=values.tolist()) for name, values in zip(categorical, categories)],
        mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
        encoded_feature_names=dataset.feature_names.tolist())
    # JSON primitives preserve fitted category order and numeric scaling exactly.
    json.dumps(state, allow_nan=False)
    return state


def save_tabular_bundle(model, path, threshold=.5):
    """Export inference state to a new directory; no dataset or optimizer is saved."""
    threshold = _threshold(threshold)
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError('Bundle schema 1 supports float32 tabular LoRA models')
    state = _preprocessor_state(model.dataset)
    profile = getattr(model.dataset, 'feature_set', None)
    raw_columns = list(state['feature_names'])
    if model.problem_name == 'compass' and profile == 'legacy':
        raw_columns.remove('length_of_stay')
        raw_columns.extend(['c_jail_in', 'c_jail_out'])
    metadata = dict(schema_version=1, feature_recipe_version=1, architecture='M1_lora_rank5',
        dataset=model.problem_name, compas_features=profile if model.problem_name == 'compass' else None,
        credit_features=profile if model.problem_name == 'credit' else None, input_dim=len(state['mean']),
        raw_columns=raw_columns, preprocessor=state, threshold=threshold,
        positive_label={'adult': 'income >50K', 'credit': 'default.payment.next.month = 1',
                        'compass': 'two_year_recid = 1'}[model.problem_name],
        training_cohort=getattr(model.dataset, 'cohort_id', None),
        prediction_cohort_filter=False, preference_meaning='two_objective_simplex_input_to_LoRA',
        unknown_categories='all_zero_one_hot_before_scaling', missing_values='reject',
        extra_columns='ignored', dtype='float32')
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    weights = path/'weights.pt'
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, weights)
    metadata['weights_sha256'] = hashlib.sha256(weights.read_bytes()).hexdigest()
    (path/'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return path


class TabularPredictor:
    """Inference-only model loaded without CSVs, split generation or fitting.

    Input is a DataFrame of raw predictors in the original CSV conventions.
    Labels and sensitive attributes are not required. Row order is preserved;
    COMPAS retrospective cohort selection is not applied to prediction rows.
    """
    def __init__(self, metadata, network):
        self.metadata = metadata
        self.network = network

    @classmethod
    def load(cls, path, device='cpu'):
        path = Path(path)
        metadata = json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        if (metadata['schema_version'] != 1 or metadata['feature_recipe_version'] != 1
                or metadata['architecture'] != 'M1_lora_rank5' or metadata['dtype'] != 'float32'):
            raise ValueError('Unsupported tabular bundle schema, feature recipe or architecture')
        if metadata['dataset'] not in ('adult', 'credit', 'compass'):
            raise ValueError('Unsupported tabular dataset')
        profile = metadata['compas_features']
        if (metadata['dataset'] == 'compass' and profile not in ('baseline', 'legacy')) or (
                metadata['dataset'] != 'compass' and profile is not None):
            raise ValueError('Invalid COMPAS feature profile')
        credit_profile = metadata.get('credit_features', 'legacy' if metadata['dataset'] == 'credit' else None)
        if (metadata['dataset'] == 'credit' and credit_profile not in ('baseline', 'legacy')) or (
                metadata['dataset'] != 'credit' and credit_profile is not None):
            raise ValueError('Invalid Credit feature profile')
        _threshold(metadata['threshold'])
        state = metadata['preprocessor']
        columns = state['numeric'] + [item['name'] for item in state['categorical']]
        if len(columns) != len(set(columns)) or set(columns) != set(state['feature_names']):
            raise ValueError('Invalid preprocessing column schema')
        if metadata['dataset'] == 'credit' and credit_profile == 'baseline' and (
                'ID' in state['feature_names'] or 'ID' in metadata['raw_columns']):
            raise ValueError('Credit baseline bundle must not include ID')
        dimension = len(state['numeric']) + sum(len(item['values']) for item in state['categorical'])
        mean, scale = np.asarray(state['mean']), np.asarray(state['scale'])
        if (dimension != metadata['input_dim'] or mean.shape != (dimension,) or scale.shape != mean.shape
                or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError('Invalid fitted preprocessing dimensions or scaling')
        weights = path/'weights.pt'
        if hashlib.sha256(weights.read_bytes()).hexdigest() != metadata['weights_sha256']:
            raise ValueError('Bundle weights checksum mismatch')
        network = TabularLoRANetwork(dimension).to(dtype=torch.float32)
        network.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        network.to(device).eval()
        return cls(metadata, network)

    def prediction_context(self, batch_size=128):
        """Describe current inference settings; does not set a tolerance or mutate state.

        Capture this alongside predictions made with the supplied batch size.
        Matching records aid diagnosis but do not guarantee bitwise equality.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        parameter = next(self.network.parameters())
        device = parameter.device
        return dict(context_version=1, batch_size=batch_size, device=str(device),
            dtype=str(parameter.dtype), python=platform.python_version(),
            platform=platform.platform(), torch=str(torch.__version__), numpy=np.__version__,
            cuda_runtime=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            matmul_precision=torch.get_float32_matmul_precision(),
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            model_training=self.network.training,
            predictor_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            bundle_weights_sha256=self.metadata['weights_sha256'])

    def transform(self, raw):
        """Apply saved cleanup, one-hot categories and scaling without fitting."""
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            raise ValueError('Expected a nonempty pandas DataFrame of raw predictors')
        if not raw.columns.is_unique:
            raise ValueError('Duplicate input column names are not supported')
        required = self.metadata['raw_columns']
        missing = sorted(set(required) - set(raw.columns))
        if missing:
            raise ValueError(f'Missing required input columns: {missing}')
        frame = raw.loc[:, required].copy()
        if frame.isna().any().any():
            raise ValueError('Missing predictor values are not supported')
        name = self.metadata['dataset']
        if name == 'adult':
            frame = adult_loader.prepare_features(frame)
        elif name == 'credit':
            frame = credit_loader.prepare_features(frame, feature_set=self.metadata.get('credit_features', 'legacy'))
        else:
            frame = compas_loader.prepare_features(frame, self.metadata['compas_features'])
        if frame.isna().any().any():
            raise ValueError('Feature construction produced missing values')
        state = self.metadata['preprocessor']
        pieces, unknown = [], {}
        for item in state['categorical']:
            values = frame[item['name']].to_numpy()
            categories = item['values']
            numeric = all(isinstance(v, Real) for v in categories)
            expected = Real if numeric else str
            if not all(isinstance(v, expected) for v in values):
                raise ValueError(f"Invalid categorical value type in {item['name']}")
            if numeric and not np.isfinite(values.astype(float)).all():
                raise ValueError(f"Nonfinite categorical values in {item['name']}")
            encoded = np.column_stack([values == v for v in categories])
            unknown[item['name']] = int((~encoded.any(axis=1)).sum())
            pieces.append(encoded.astype(np.float64))
        for name in state['numeric']:
            if not pd.api.types.is_numeric_dtype(frame[name]):
                raise ValueError(f'Expected numeric predictor: {name}')
            pieces.append(frame[[name]].to_numpy(dtype=np.float64))
        features = np.column_stack(pieces)
        features = (features - np.asarray(state['mean'])) / np.asarray(state['scale'])
        features = features.astype(np.float32)
        if not np.isfinite(features).all():
            raise ValueError('Predictors must produce finite float32 features')
        return features, unknown

    def predict(self, raw, preferences, batch_size=128):
        """Return logits/probabilities/classes as (preferences, input rows) arrays."""
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        device = next(self.network.parameters()).device
        prefs = torch.as_tensor(preferences, dtype=torch.float32, device=device)
        if (prefs.ndim != 2 or prefs.shape[1] != 2 or not len(prefs)
                or not torch.isfinite(prefs).all() or (prefs < 0).any()
                or not torch.allclose(prefs.sum(dim=1), torch.ones_like(prefs[:, 0]), atol=1e-6, rtol=0)):
            raise ValueError('Expected finite nonnegative preferences with shape (n, 2) and row sum 1')
        features, unknown = self.transform(raw)
        with torch.no_grad():
            logits = np.stack([torch.cat([
                self.network(torch.as_tensor(features[start:start+batch_size], device=device), pref)['logits'].cpu()
                for start in range(0, len(features), batch_size)]).numpy() for pref in prefs])
        values = torch.from_numpy(logits).double()
        threshold = self.metadata['threshold']
        return dict(logits=logits, probabilities=torch.sigmoid(values).numpy(),
            predicted_labels=(values >= np.log(threshold/(1-threshold))).numpy().astype(np.int64),
            row_positions=np.arange(len(raw)), unknown_category_counts=unknown,
            threshold=threshold)
