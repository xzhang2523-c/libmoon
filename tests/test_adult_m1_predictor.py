import json
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.pipeline import Pipeline
from libmoon.model.adult_m1_predictor import AdultM1Predictor,save_adult_m1_bundle
from libmoon.model.fair_model import FullyConnected
from libmoon.problem.mtl.loaders.adult_loader import Adult,prepare_features

@pytest.fixture
def inputs(tmp_path):
    raw=pd.DataFrame(dict(age=np.arange(40)+20,workclass=['Private']*40,
        occupation=['Prof-specialty','Craft-repair']*20,**{'native-country':['United-States']*40},
        education=['Bachelors','Masters']*20,**{'marital-status':['Never-married']*40},
        gender=['Male','Female']*20,income=['<=50K','>50K']*20))
    root=tmp_path/'adult';root.mkdir();raw.to_csv(root/'adult.csv',index=False)
    data=Adult('train',data_root=tmp_path);model=FullyConnected((data.x.shape[1],),architecture='M1').float()
    return raw,data,model

def test_raw_rows_consume_saved_training_vocabulary_without_fits(tmp_path,inputs,monkeypatch):
    raw,data,model=inputs;rng=torch.get_rng_state().clone()
    save_adult_m1_bundle(model,data,tmp_path/'bundle');assert torch.equal(rng,torch.get_rng_state())
    predictor=AdultM1Predictor.load(tmp_path/'bundle');assert torch.equal(rng,torch.get_rng_state())
    expected=data.preprocessor.transform(prepare_features(raw)).astype(np.float32)
    monkeypatch.setattr(Pipeline,'fit',lambda *a,**k:(_ for _ in ()).throw(AssertionError('inference tried to fit')))
    actual,_=predictor.transform(raw.drop(columns=['income','gender']));np.testing.assert_array_equal(actual,expected)
    out=predictor.predict(raw.drop(columns=['income','gender']),batch_size=40)
    with torch.no_grad():logits=model(torch.tensor(expected))['logits'].squeeze(-1).numpy()
    np.testing.assert_array_equal(out['logits'],logits)
    unknown=raw.iloc[:1].copy();unknown['native-country']='UnknownInTraining'
    _,counts=predictor.transform(unknown);assert counts['native-country']==1

def test_bundle_rejects_different_graph_or_changed_weights(tmp_path,inputs):
    raw,data,model=inputs
    with pytest.raises(ValueError,match='original M1'):save_adult_m1_bundle(FullyConnected((data.x.shape[1],),'M2'),data,tmp_path/'bad')
    bundle=save_adult_m1_bundle(model,data,tmp_path/'good');weights=bundle/'weights.pt'
    weights.write_bytes(weights.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='weights differ'):AdultM1Predictor.load(bundle)
