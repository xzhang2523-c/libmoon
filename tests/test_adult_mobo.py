import numpy as np
import pandas as pd
import pytest

from libmoon.problem.mtl import adult_mobo


def make_data(path):
    rows=[]
    for i in range(160):
        rows.append(dict(age=20+i%50, workclass='Private', occupation='Sales',
            **{'native-country':'United-States', 'education':'Bachelors',
               'marital-status':'Never-married', 'gender':('Male' if i%2==0 else 'Female'),
               'income':('>50K' if i%4<2 else '<=50K')}))
    pd.DataFrame(rows).to_csv(path,index=False)


def test_adult_objectives_and_training_only_split(tmp_path,monkeypatch):
    path=tmp_path/'adult.csv';make_data(path)
    captures=[]
    real_prepare=adult_mobo.prepare_features
    def check_features(raw, **kwargs):
        frame=real_prepare(raw,**kwargs)
        assert 'gender' not in frame and 'income' not in frame
        return frame
    class ControlledModel:
        def __init__(self,**kwargs):captures.append(kwargs);self.n_iter_=np.array([1])
        def fit(self,x,y):
            assert x.shape[0]==len(y)==112
            return self
        def decision_function(self,x):return np.linspace(-2,2,x.shape[0])
    monkeypatch.setattr(adult_mobo,'prepare_features',check_features)
    monkeypatch.setattr(adult_mobo,'LogisticRegression',ControlledModel)
    p=adult_mobo.AdultFairnessHPO(path,split_seed=7)
    assert len(p.train_indices)==112 and len(p.validation_indices)==len(p.heldout_indices)==24
    assert len(set(p.train_indices) | set(p.validation_indices) | set(p.heldout_indices))==160
    candidate=np.array([[.4,.5,.25]])
    actual=p.evaluate(candidate)
    scores=np.linspace(-2,2,len(p.validation_y))
    threshold=.2+.6*candidate[0,2]
    predicted=1/(1+np.exp(-scores))>=threshold
    error=np.mean(predicted!=p.validation_y)
    a=predicted[p.validation_group==0].mean()
    b=predicted[p.validation_group==1].mean()
    np.testing.assert_allclose(actual,[[error,abs(a-b)]],rtol=0,atol=0)
    assert captures[0]['C']==pytest.approx(10**(-3+5*.4))
    assert captures[0]['class_weight']=={0:1.,1:1.}
    assert p.metadata['heldout_evaluated'] is False
    assert p.metadata['sensitive_feature_included'] is False


def test_adult_rejects_invalid_oracle_inputs_before_fitting(tmp_path,monkeypatch):
    path=tmp_path/'adult.csv';make_data(path)
    p=adult_mobo.AdultFairnessHPO(path,split_seed=7)
    monkeypatch.setattr(adult_mobo,'LogisticRegression',lambda **kwargs:pytest.fail('invalid input fit a model'))
    for x in ([[0,1]], [[0,1,2]], [[0,np.nan,1]]):
        with pytest.raises(ValueError):p.evaluate(x)
