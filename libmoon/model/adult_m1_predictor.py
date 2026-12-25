"""Original M1 inference from raw Adult rows and saved train-only preprocessing."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from libmoon.model.fair_model import FullyConnected
from libmoon.model.tabular_predictor import TabularPredictor, _preprocessor_state, _threshold
from libmoon.problem.mtl.loaders.adult_loader import Adult

SCHEMA = 'libmoon.adult_m1.bundle.v1'


def _validate(metadata):
    if (metadata.get('schema') != SCHEMA or metadata.get('architecture') != 'M1_128_128_1'
            or metadata.get('dataset') != 'adult' or metadata.get('dtype') != 'float32'):
        raise ValueError('Unsupported Adult M1 bundle')
    _threshold(metadata['threshold'])
    state = metadata['preprocessor']
    columns = state['numeric'] + [v['name'] for v in state['categorical']]
    if (len(columns) != len(set(columns)) or set(columns) != set(state['feature_names'])
            or set(metadata['raw_columns']) != set(columns)):
        raise ValueError('Preprocessing column identity differs')
    if any(not v['values'] or len(v['values']) != len(set(v['values'])) for v in state['categorical']):
        raise ValueError('Invalid saved categorical vocabulary')
    dimension = len(state['numeric']) + sum(len(v['values']) for v in state['categorical'])
    mean, scale = np.asarray(state['mean']), np.asarray(state['scale'])
    if (dimension != metadata['input_dim'] or mean.shape != (dimension,) or scale.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError('Invalid saved training preprocessing dimensions')


def save_adult_m1_bundle(model, training_dataset, path, *, threshold=.5, metadata=None):
    """Save an existing M1 and its TRAINING dataset's fitted preprocessing.

    No fitting, training, validation selection, or dataset copying occurs here.
    Input dimension follows the supplied fitted vocabulary, without padding to
    the historical whole-data dimension. Tensor weights use a separate schema
    from the conditional LoRA predictor.
    """
    if not isinstance(training_dataset,Adult) or training_dataset.split != 'train':
        raise ValueError('Supply the training dataset with its fitted preprocessor')
    state = _preprocessor_state(training_dataset)
    dimension = len(state['mean'])
    if not isinstance(model,FullyConnected):raise ValueError('Expected an original FullyConnected M1 model')
    with torch.random.fork_rng(devices=[]):
        reference = FullyConnected((dimension,), architecture='M1').state_dict()
    actual = model.state_dict()
    if actual.keys() != reference.keys() or any(actual[k].shape != reference[k].shape for k in reference):
        raise ValueError('Expected the original M1 hidden128/128 network and matching input dimension')
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in actual.values()):
        raise ValueError('Expected finite float32 M1 weights')
    value = dict(schema=SCHEMA,architecture='M1_128_128_1',dataset='adult',dtype='float32',
        input_dim=dimension,preprocessor=state,raw_columns=list(state['feature_names']),
        threshold=_threshold(threshold),positive_label='income >50K',
        preprocessing_fit='training_split_only',case=f'adult_train_only_vocab{dimension}',
        unknown_categories='all_zero_one_hot_before_scaling',extra_columns='ignored',
        metadata=json.loads(json.dumps(metadata or {},allow_nan=False)))
    _validate(value)
    path = Path(path);path.mkdir(parents=True,exist_ok=False)
    weights=path/'weights.pt';torch.save({k:v.detach().cpu().clone() for k,v in actual.items()},weights)
    value['weights_sha256']=hashlib.sha256(weights.read_bytes()).hexdigest()
    (path/'metadata.json').write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return path


class AdultM1Predictor:
    """Consume unlabelled raw rows without CSV cohorts or sklearn fitting."""
    def __init__(self,metadata,network):self.metadata,self.network=metadata,network

    @classmethod
    def load(cls,path,device='cpu'):
        path=Path(path);metadata=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        _validate(metadata);weights=path/'weights.pt'
        if hashlib.sha256(weights.read_bytes()).hexdigest()!=metadata['weights_sha256']:
            raise ValueError('M1 bundle weights differ')
        # Construction does not advance the caller's global training RNG.
        with torch.random.fork_rng(devices=[]):
            network=FullyConnected((metadata['input_dim'],),architecture='M1').float()
        state=torch.load(weights,map_location='cpu',weights_only=True)
        if any(v.dtype!=torch.float32 or not torch.isfinite(v).all() for v in state.values()):
            raise ValueError('Invalid M1 weight dtype or values')
        network.load_state_dict(state,strict=True);network.to(device).eval()
        return cls(metadata,network)

    def transform(self,raw):
        # The existing raw cleanup/JSON vocabulary consumer is independent of
        # the LoRA forward graph and never fits on prediction rows.
        return TabularPredictor.transform(self,raw)

    def predict(self,raw,*,batch_size=128):
        if type(batch_size) is not int or batch_size<1:raise ValueError('Positive integer batch size required')
        features,unknown=self.transform(raw);device=next(self.network.parameters()).device
        with torch.no_grad():
            logits=torch.cat([self.network(torch.as_tensor(features[i:i+batch_size],device=device))['logits'].cpu()
                              for i in range(0,len(features),batch_size)]).squeeze(-1).numpy()
        threshold=self.metadata['threshold'];values=torch.tensor(logits,dtype=torch.float64)
        return dict(logits=logits,probabilities=torch.sigmoid(values).numpy(),
            predicted_labels=(logits.astype(float)>=np.log(threshold/(1-threshold))).astype(np.int64),
            row_positions=np.arange(len(features)),unknown_category_counts=unknown,threshold=threshold)
