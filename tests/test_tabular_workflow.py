from libmoon.metrics.prediction import assert_logits_close, POLICY_ID, LOGIT_RTOL, LOGIT_ATOL
import numpy as np
import pandas as pd
import pytest
import torch
from libmoon.problem.mtl.loaders import Adult, Credit, Compas
from libmoon.problem.mtl.loaders.tabular import split_indices


@pytest.mark.parametrize('profile',['baseline','legacy'])
@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason='CUDA unavailable'))])
def test_credit_profile_bundle_and_old_metadata(data_root,tmp_path,profile,device):
    import json
    from libmoon.model.lora_model import MTLPSLLoRAModel
    from libmoon.model.tabular_predictor import TabularPredictor
    path=data_root/'credit/credit.csv'
    raw=pd.read_csv(path);raw.insert(0,'ID',np.arange(len(raw))+1);raw.to_csv(path,index=False)
    model=MTLPSLLoRAModel('credit',data_root=data_root,credit_features=profile,batch_size=16).to(device)
    assert ('ID' in model.dataset.raw_feature_names)==(profile=='legacy')
    model.optimize(1)
    prefs=[[.2,.8],[.8,.2]]
    expected=model.predict(prefs,split='val')
    bundle=model.save_bundle(tmp_path/'credit-bundle')
    metadata=json.loads((bundle/'metadata.json').read_text())
    assert metadata['compas_features'] is None and metadata['credit_features']==profile
    if profile=='legacy':
        # Schema 1 bundles written before Credit profiles lack this field.
        metadata.pop('credit_features')
        (bundle/'metadata.json').write_text(json.dumps(metadata))
    predictor=TabularPredictor.load(bundle)
    rows=raw.iloc[expected['row_indices']]
    if profile=='baseline':rows=rows.drop(columns=['ID'])
    actual=predictor.predict(rows,prefs)
    assert_logits_close(actual['logits'], expected['logits'])
    if profile=='baseline':
        altered=rows.assign(ID=np.arange(len(rows))*1e9)
        np.testing.assert_array_equal(predictor.predict(altered,prefs)['logits'],actual['logits'])
    else:
        with pytest.raises(ValueError,match='Missing required'):
            predictor.predict(rows.drop(columns=['ID']),prefs)


def test_credit_baseline_excludes_identifier_without_changing_split(data_root):
    from libmoon.util.mtl import get_dataset
    path=data_root/'credit/credit.csv'
    raw=pd.read_csv(path);raw.insert(0,'ID',np.arange(len(raw))+1);raw.to_csv(path,index=False)
    baseline=get_dataset('credit',data_root=data_root,credit_features='baseline')
    legacy=get_dataset('credit',data_root=data_root,credit_features='legacy')
    default=get_dataset('credit',data_root=data_root)
    np.testing.assert_array_equal(default.x,legacy.x)
    np.testing.assert_array_equal(baseline.row_indices,legacy.row_indices)
    np.testing.assert_array_equal(baseline.y,legacy.y)
    np.testing.assert_array_equal(baseline.s,legacy.s)
    assert baseline.x.shape[1]+1==legacy.x.shape[1]
    raw['ID']=np.random.default_rng(71).permutation(len(raw))*100
    raw.to_csv(path,index=False)
    after=get_dataset('credit',data_root=data_root,credit_features='baseline')
    np.testing.assert_array_equal(after.x,baseline.x)
    with pytest.raises(ValueError,match='only valid'):
        get_dataset('adult',data_root=data_root,credit_features='baseline')
    with pytest.raises(ValueError,match='baseline or legacy'):
        get_dataset('credit',data_root=data_root,credit_features='invalid')


def test_credit_bundle_rejects_profile_mislabel(data_root,tmp_path):
    import json
    from libmoon.model.lora_model import MTLPSLLoRAModel
    from libmoon.model.tabular_predictor import TabularPredictor
    path=data_root/'credit/credit.csv'
    raw=pd.read_csv(path);raw['ID']=np.arange(len(raw));raw.to_csv(path,index=False)
    model=MTLPSLLoRAModel('credit',data_root=data_root,credit_features='legacy')
    bundle=model.save_bundle(tmp_path/'mislabeled')
    metadata=json.loads((bundle/'metadata.json').read_text())
    metadata['credit_features']='baseline'
    (bundle/'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='must not include ID'):
        TabularPredictor.load(bundle)


@pytest.fixture
def data_root(tmp_path):
    n = 80
    i = np.arange(n)
    common = {'measurement': i.astype(float)}
    adult = pd.DataFrame(dict(common, workclass=['Private'] * n, occupation=['Sales'] * n,
        **{'native-country': ['United-States'] * n, 'marital-status': ['Never-married'] * n},
        education=['Bachelors'] * n, income=np.where(i % 3, '<=50K', '>50K'),
        gender=np.where(i % 2, 'Male', 'Female')))
    credit = pd.DataFrame(dict(common, SEX=i % 2 + 1, **{'default.payment.next.month': i % 3 == 0}))
    for col in ['EDUCATION', 'MARRIAGE', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']:
        credit[col] = i % 3
    compas = pd.DataFrame(dict(age=20 + i, c_charge_degree=['F'] * n, race=['Other'] * n,
        age_cat=['25 - 45'] * n, score_text=['Low'] * n, sex=np.where(i % 2, 'Male', 'Female'),
        priors_count=i % 4, days_b_screening_arrest=np.zeros(n), decile_score=i % 10,
        is_recid=i % 2, two_year_recid=(i % 3 == 0).astype(int),
        c_jail_in=['2013-01-01 00:00:00'] * n, c_jail_out=['2013-01-03 00:00:00'] * n))
    for name, frame in [('adult', adult), ('credit', credit), ('compas', compas)]:
        (tmp_path / name).mkdir()
        frame.to_csv(tmp_path / name / f'{name}.csv', index=False)
    return tmp_path


@pytest.mark.parametrize("problem", ["VLMOP1", "adult"])
def test_lora_demo_writes_relative_results(problem, data_root, tmp_path, monkeypatch):
    import runpy
    import sys
    import matplotlib.pyplot as plt
    from libmoon.model import lora_model

    work = tmp_path / "demo"
    work.mkdir()
    monkeypatch.chdir(work)
    args = ["lora_model", "--epoch", "1"]
    if problem == "adult":
        args.extend(["--problem-name", problem, "--data-root", str(data_root), "--eval-num", "3"])
    monkeypatch.setattr(sys, "argv", args)
    try:
        if problem == "VLMOP1":
            lora_model.evaluate_synthetic(None, None)
        else:
            runpy.run_module(lora_model.__name__, run_name="__main__")
    finally:
        plt.close("all")
    folder = work / "results" / "lora" / problem
    assert {p.name for p in folder.iterdir()} == {"res.pickle", "res.pdf", "loss.pdf"}
    assert all(p.stat().st_size > 0 for p in folder.iterdir())


@pytest.mark.parametrize('name,cls,feature,category', [
    ('adult', Adult, 'measurement', 'occupation'), ('credit', Credit, 'measurement', 'PAY_0'),
    ('compas', Compas, 'age', 'race')])
def test_preprocessing_never_learns_from_heldout_rows(data_root, name, cls, feature, category):
    before = cls('train', data_root=data_root)
    val = cls('val', data_root=data_root); test = cls('test', data_root=data_root)
    assert not set(before.row_indices) & set(val.row_indices)
    assert not set(before.row_indices) & set(test.row_indices)
    assert not set(val.row_indices) & set(test.row_indices)
    assert len(before) + len(val) + len(test) == 80
    np.testing.assert_allclose(before.x.mean(dim=0), 0, atol=1e-6)
    path = data_root / name / f'{name}.csv'
    frame = pd.read_csv(path)
    heldout = np.r_[split_indices(80)['val'], split_indices(80)['test']]
    frame.loc[heldout, feature] = 1e9
    frame.loc[heldout, category] = 99 if name == 'credit' else 'heldout-only'
    frame.to_csv(path, index=False)
    after = cls('train', data_root=data_root)
    torch.testing.assert_close(after.x, before.x)
    np.testing.assert_array_equal(after.feature_names, before.feature_names)
    assert cls('test', data_root=data_root).x.shape[1] == before.x.shape[1]


@pytest.mark.parametrize('name,compas_features', [('adult', None), ('credit', None),
                                               ('compass', 'legacy'), ('compass', 'baseline')])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA is unavailable in this PyTorch environment'))])
def test_lora_train_save_reload_and_heldout_evaluation(data_root, tmp_path, name, compas_features, device):
    from libmoon.model.lora_model import MTLPSLLoRAModel
    torch.manual_seed(4)
    model = MTLPSLLoRAModel(name, batch_size=11, data_root=data_root, compas_features=compas_features).to(device)
    before = model.A1.detach().clone()
    losses = model.optimize(1)  # Last batch has one row: preserve BCE batch dimension.
    assert np.isfinite(losses).all()
    assert not torch.equal(before, model.A1)
    prefs = torch.tensor([[.3, .7], [.7, .3]], device=device)
    result = model.evaluate(prefs, batch_size=3)
    np.testing.assert_allclose(result, model.evaluate(prefs, batch_size=16), rtol=1e-5, atol=1e-7)
    assert result.shape == (2, 2)
    # Explicitly compare with one forward/objective calculation over test rows.
    from libmoon.util.mtl import get_dataset
    test = get_dataset(name, 'test', data_root=data_root, compas_features=compas_features)
    with torch.no_grad():
        logits = model(test.x.to(device), prefs[0])['logits']
        direct = [obj(logits, labels=test.y.to(device), sensible_attribute=test.s.to(device)).item() for obj in model.obj_arr]
    np.testing.assert_allclose(result[0], direct, rtol=1e-5)
    # Predictions keep row/group alignment and whole-split confusion counts.
    from libmoon.metrics import binary_fairness_report
    assert model.training
    predicted = model.predict(prefs, batch_size=3)
    assert model.training
    np.testing.assert_array_equal(predicted['row_indices'], test.row_indices)
    np.testing.assert_array_equal(predicted['labels'], test.y)
    np.testing.assert_array_equal(predicted['sensitive'], test.s)
    assert_logits_close(predicted['logits'][0], logits.cpu())
    reports = model.evaluate_fairness(prefs, batch_size=3)
    assert reports == model.evaluate_fairness(prefs, batch_size=16)
    assert reports == [binary_fairness_report(values, test.y, test.s) for values in predicted['logits']]
    assert all(sum(group['n'] for group in report['groups'].values()) == len(test) for report in reports)
    model.eval()
    model.evaluate_fairness(prefs, split='val')
    assert not model.training
    checkpoint = tmp_path / (name + '.pt')
    torch.save(model.state_dict(), checkpoint)
    restored = MTLPSLLoRAModel(name, data_root=data_root, compas_features=compas_features).to(device)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    np.testing.assert_allclose(restored.evaluate(prefs), result, rtol=1e-5, atol=1e-7)
    assert restored.evaluate_fairness(prefs) == reports


def test_missing_external_data_is_actionable(tmp_path):
    with pytest.raises(FileNotFoundError, match='data_root'):
        Adult(data_root=tmp_path)


@pytest.mark.parametrize('name', ['adult', 'credit', 'compass'])
def test_tabular_cli_persists_recomputable_reports(data_root, tmp_path, name):
    import json
    import os
    import subprocess
    import sys
    import libmoon
    from pathlib import Path
    from sklearn.metrics import confusion_matrix

    example = Path(__file__).resolve().parents[1] / 'examples' / 'tabular_workflow.py'
    output = tmp_path / 'cli-result'
    if name == 'credit':
        path = data_root/'credit/credit.csv'
        raw = pd.read_csv(path); raw['ID'] = np.arange(len(raw)); raw.to_csv(path, index=False)
    # Bind the child to the same package as pytest, including source-tree tests
    # with an older wheel installed. Distribution validation binds to site-packages.
    env = dict(os.environ, PYTHONPATH=str(Path(libmoon.__file__).resolve().parents[1]))
    completed = subprocess.run([sys.executable, str(example), '--dataset', name, '--data-root', str(data_root),
                               '--output-dir', str(output), '--threshold', '.6'], env=env, capture_output=True)
    assert completed.returncode == 0, completed.stderr.decode('utf-8', errors='replace')
    metadata = json.loads((output / 'metadata.json').read_text())
    assert metadata['device'] == ('cuda' if torch.cuda.is_available() else 'cpu')
    assert metadata['fairness_threshold'] == .6
    assert metadata['reload_check'] == dict(scope='same_selected_device', policy=POLICY_ID, rtol=LOGIT_RTOL, atol=LOGIT_ATOL, batch_size=128)
    assert metadata['reload_prediction_context']['device'].split(':')[0] == metadata['device']
    if name == 'credit':
        assert metadata['credit_features'] == 'baseline'
        assert 'ID' not in metadata['raw_feature_names']
    if name == 'compass':
        assert metadata['compas_features'] == 'baseline'
        assert metadata['raw_feature_names'] == ['age', 'c_charge_degree', 'race', 'age_cat', 'priors_count']
        assert metadata['cohort_id'] == 'libmoon_compas_legacy_filter_v1'
    reports = json.loads((output / 'fairness.json').read_text())
    for split in ('val', 'test'):
        with np.load(output / f'{split}-predictions.npz') as arrays:
            assert len(np.unique(arrays['row_indices'])) == len(arrays['labels'])
            for logits, report in zip(arrays['logits'], reports[split]):
                # Independent thresholding and sklearn counts over persisted data.
                prediction = (1 / (1 + np.exp(-logits.astype(np.float64)))) >= .6
                for group in (0, 1):
                    mask = arrays['sensitive'] == group
                    tn, fp, fn, tp = confusion_matrix(arrays['labels'][mask], prediction[mask], labels=[0, 1]).ravel()
                    actual = report['groups'][str(group)]
                    assert (actual['tn'], actual['fp'], actual['fn'], actual['tp']) == (tn, fp, fn, tp)


def test_compas_baseline_is_invariant_to_outcomes_and_unused_columns(data_root):
    before = {split: Compas(split, data_root=data_root, feature_set='baseline') for split in ('train', 'val', 'test')}
    path = data_root / 'compas/compas.csv'
    frame = pd.read_csv(path)
    frame['is_recid'] = 1 - frame['is_recid']  # Keep cohort eligibility fixed.
    frame['two_year_recid'] = 1 - frame['two_year_recid']
    frame['score_text'] = 'High'
    frame['decile_score'] = np.arange(len(frame)) * 100
    frame['days_b_screening_arrest'] = 29
    frame['c_jail_in'] = 'invalid and unused'
    frame['c_jail_out'] = 'invalid and unused'
    frame['unknown_future_outcome'] = frame['two_year_recid']
    frame.to_csv(path, index=False)
    for split, old in before.items():
        after = Compas(split, data_root=data_root, feature_set='baseline')
        torch.testing.assert_close(old.x, after.x, rtol=0, atol=0)
        torch.testing.assert_close(1 - old.y, after.y)
        np.testing.assert_array_equal(old.row_indices, after.row_indices)
        assert after.raw_feature_names == ['age', 'c_charge_degree', 'race', 'age_cat', 'priors_count']


def test_compas_profiles_share_cohort_and_legacy_matches_original_formula(data_root):
    from libmoon.problem.mtl.loaders.compas_loader import load_dataset
    path = data_root / 'compas/compas.csv'
    raw = pd.read_csv(path)
    raw.loc[0, 'days_b_screening_arrest'] = 31
    raw.loc[1, 'is_recid'] = -1
    raw.loc[2, 'c_charge_degree'] = 'O'
    raw.loc[3, 'c_jail_out'] = '2012-12-31 23:00:00'  # Old .dt.days floors to -1.
    raw.to_csv(path, index=False)
    selected = raw[(raw.days_b_screening_arrest <= 30) & (raw.days_b_screening_arrest >= -30)
                   & (raw.is_recid != -1) & (raw.c_charge_degree != 'O') & (raw.score_text != 'N/A')].copy()
    selected['length_of_stay'] = (pd.to_datetime(selected.c_jail_out) - pd.to_datetime(selected.c_jail_in)).dt.days
    expected = selected[['age', 'c_charge_degree', 'race', 'age_cat', 'score_text', 'priors_count',
                         'days_b_screening_arrest', 'decile_score', 'is_recid', 'length_of_stay']]
    actual, labels, sensitive = load_dataset(path, 'sex', return_frame=True)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.loc[3, 'length_of_stay'] == -1
    np.testing.assert_array_equal(labels, selected.two_year_recid)
    np.testing.assert_array_equal(sensitive, selected.sex.map({'Male': 0, 'Female': 1}))
    for split in ('train', 'val', 'test'):
        legacy = Compas(split, data_root=data_root)
        baseline = Compas(split, data_root=data_root, feature_set='baseline')
        assert legacy.feature_set == 'legacy'
        np.testing.assert_array_equal(legacy.row_indices, baseline.row_indices)
        torch.testing.assert_close(legacy.y, baseline.y)
        torch.testing.assert_close(legacy.s, baseline.s)


def test_compas_feature_option_is_validated(data_root):
    from libmoon.util.mtl import get_dataset
    with pytest.raises(ValueError, match='feature_set'):
        Compas(data_root=data_root, feature_set='misspelled')
    with pytest.raises(ValueError, match='only valid'):
        get_dataset('adult', data_root=data_root, compas_features='baseline')
    with pytest.raises(ValueError, match='sensitive attribute'):
        Compas(data_root=data_root, sensible_attribute='race')


@pytest.mark.parametrize('name,profile', [('adult', None), ('credit', None),
                                        ('compass', 'baseline'), ('compass', 'legacy')])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_portable_bundle_matches_sklearn_and_trained_network(data_root, tmp_path, name, profile, device, monkeypatch):
    from libmoon.model.lora_model import MTLPSLLoRAModel
    from libmoon.model.tabular_predictor import TabularPredictor
    from libmoon.util.mtl import get_dataset
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    torch.manual_seed(21)
    model = MTLPSLLoRAModel(name, data_root=data_root, compas_features=profile).to(device)
    model.optimize(1)
    prefs = [[.2, .8], [.8, .2]]
    expected = model.predict(prefs)
    heldout = get_dataset(name, 'test', data_root=data_root, compas_features=profile)
    folder = 'compas' if name == 'compass' else name
    raw = pd.read_csv(data_root/folder/f'{folder}.csv').iloc[expected['row_indices']]
    bundle = model.save_bundle(tmp_path/'portable', threshold=.6)
    def no_fit(*args, **kwargs):
        raise AssertionError('Loading or predicting must not fit preprocessing')
    monkeypatch.setattr(Pipeline, 'fit', no_fit)
    monkeypatch.setattr(ColumnTransformer, 'fit', no_fit)
    # Remove the original dataset path before loading; weights were saved on GPU
    # where available, but portable loading and prediction here are on CPU.
    (data_root/folder).rename(data_root/(folder+'-unavailable'))
    predictor = TabularPredictor.load(bundle)
    assert next(predictor.network.parameters()).device.type == 'cpu'
    assert predictor.metadata['compas_features'] == profile
    inputs = raw.loc[:, predictor.metadata['raw_columns']]
    encoded, _ = predictor.transform(inputs)
    np.testing.assert_allclose(encoded, heldout.x, rtol=0, atol=0)
    actual = predictor.predict(inputs[inputs.columns[::-1]], prefs, batch_size=3)
    assert_logits_close(actual['logits'], expected['logits'])
    np.testing.assert_allclose(actual['probabilities'], 1/(1+np.exp(-actual['logits'].astype(float))), atol=1e-12)
    np.testing.assert_array_equal(actual['predicted_labels'], actual['logits'].astype(float) >= np.log(.6/.4))
    np.testing.assert_array_equal(actual['row_positions'], np.arange(len(inputs)))
    # Extra columns, including targets, never enter the predictor.
    extra = inputs.assign(future_label=123)
    np.testing.assert_allclose(predictor.predict(extra, prefs, batch_size=3)['logits'], actual['logits'], atol=0, rtol=0)


@pytest.fixture
def adult_predictor(data_root, tmp_path):
    from libmoon.model.lora_model import MTLPSLLoRAModel
    from libmoon.model.tabular_predictor import TabularPredictor
    model = MTLPSLLoRAModel('adult', data_root=data_root)
    predictor = TabularPredictor.load(model.save_bundle(tmp_path/'portable'))
    raw = pd.read_csv(data_root/'adult/adult.csv').loc[:, predictor.metadata['raw_columns']]
    return predictor, raw


def test_unknown_categories_follow_fitted_ignore_policy(adult_predictor):
    predictor, raw = adult_predictor
    raw.loc[0, 'occupation'] = 'never-seen-at-training'
    state = predictor.metadata['preprocessor']
    encoded, unknown = predictor.transform(raw)
    assert unknown['occupation'] == 1
    offset = 0
    for item in state['categorical']:
        if item['name'] == 'occupation':
            indices = slice(offset, offset+len(item['values']))
            unscaled = encoded[0, indices]*np.asarray(state['scale'])[indices]+np.asarray(state['mean'])[indices]
            np.testing.assert_allclose(unscaled, 0, atol=1e-7)
        offset += len(item['values'])
    assert predictor.predict(raw, [[.5, .5]])['unknown_category_counts']['occupation'] == 1


@pytest.mark.parametrize('damage', ['missing_column', 'missing_value', 'infinity', 'numeric_text', 'duplicate', 'empty'])
def test_invalid_new_inputs_fail_explicitly(adult_predictor, damage):
    predictor, raw = adult_predictor
    if damage == 'missing_column':
        raw = raw.drop(columns='measurement')
    elif damage == 'missing_value':
        raw.loc[0, 'occupation'] = None
    elif damage == 'infinity':
        raw.loc[0, 'measurement'] = np.inf
    elif damage == 'numeric_text':
        raw['measurement'] = raw['measurement'].astype(str)
    elif damage == 'duplicate':
        raw = pd.concat([raw, raw[['measurement']]], axis=1)
    else:
        raw = raw.iloc[:0]
    with pytest.raises(ValueError):
        predictor.predict(raw, [[.5, .5]])


def test_bundle_rejects_invalid_preferences_and_damaged_weights(adult_predictor, tmp_path):
    from libmoon.model.tabular_predictor import TabularPredictor
    predictor, raw = adult_predictor
    for prefs in ([[1, 1]], [[-1, 2]], [[np.nan, 1]], [], [.5, .5]):
        with pytest.raises(ValueError, match='preferences'):
            predictor.predict(raw, prefs)
    weights = tmp_path/'portable/weights.pt'
    weights.write_bytes(weights.read_bytes()+b'damaged')
    with pytest.raises(ValueError, match='checksum'):
        TabularPredictor.load(weights.parent)


def test_bundle_predict_cli_in_fresh_directory_without_training_csv(data_root, tmp_path):
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import libmoon
    from libmoon.model.lora_model import MTLPSLLoRAModel
    from libmoon.model.tabular_predictor import TabularPredictor
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = MTLPSLLoRAModel('adult', data_root=data_root).to(device)
    model.optimize(1)
    prefs = [[.2, .8], [.5, .5]]
    expected = model.predict(prefs)
    fresh = tmp_path/'inference-only'
    fresh.mkdir()
    bundle = model.save_bundle(fresh/'bundle')
    columns = TabularPredictor.load(bundle).metadata['raw_columns']
    pd.read_csv(data_root/'adult/adult.csv').iloc[expected['row_indices']][columns].to_csv(fresh/'input.csv', index=False)
    (fresh/'prefs.json').write_text(json.dumps(prefs), encoding='utf-8')
    (data_root/'adult').rename(data_root/'adult-unavailable')
    example = Path(__file__).resolve().parents[1]/'examples/tabular_predict.py'
    env = dict(os.environ, PYTHONPATH=str(Path(libmoon.__file__).resolve().parents[1]), CUDA_VISIBLE_DEVICES='')
    result = subprocess.run([sys.executable, str(example), '--bundle', 'bundle', '--input', 'input.csv',
        '--prefs', 'prefs.json', '--output', 'predictions.npz', '--device', 'cpu'],
        cwd=fresh, env=env, capture_output=True)
    assert result.returncode == 0, result.stderr.decode('utf-8', errors='replace')
    with np.load(fresh/'predictions.npz', allow_pickle=False) as saved:
        assert_logits_close(saved['logits'], expected['logits'])
        assert saved['logits'].shape == (2, len(expected['labels']))
        context = json.loads(saved['prediction_context_json'].item())
        assert context['device'] == 'cpu' and context['batch_size'] == 128
        assert context['dtype'] == 'torch.float32' and context['gpu'] is None
        import hashlib
        assert context['input_csv_sha256'] == hashlib.sha256((fresh/'input.csv').read_bytes()).hexdigest()
        assert context['preferences_sha256'] == hashlib.sha256((fresh/'prefs.json').read_bytes()).hexdigest()
        assert context['bundle_metadata_sha256'] == hashlib.sha256((bundle/'metadata.json').read_bytes()).hexdigest()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_prediction_context_is_observational(adult_predictor, device):
    import json
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    predictor, raw = adult_predictor
    predictor.network.to(device)
    before = predictor.predict(raw, [[.5, .5]], batch_size=3)
    settings = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
                torch.backends.cuda.matmul.allow_tf32)
    context = predictor.prediction_context(batch_size=3)
    json.dumps(context, allow_nan=False)
    assert context['device'].split(':')[0] == device
    assert context['batch_size'] == 3 and context['dtype'] == 'torch.float32'
    assert not context['model_training']
    assert context['bundle_weights_sha256'] == predictor.metadata['weights_sha256']
    assert bool(context['gpu']) == (device == 'cuda')
    assert settings == (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
                        torch.backends.cuda.matmul.allow_tf32)
    after = predictor.predict(raw, [[.5, .5]], batch_size=3)
    np.testing.assert_array_equal(before['logits'], after['logits'])


def test_compas_prediction_preserves_rows_without_cohort_or_outcome_fields(data_root, tmp_path):
    from libmoon.model.lora_model import MTLPSLLoRAModel
    from libmoon.model.tabular_predictor import TabularPredictor
    model = MTLPSLLoRAModel('compass', data_root=data_root, compas_features='baseline')
    predictor = TabularPredictor.load(model.save_bundle(tmp_path/'portable'))
    raw = pd.read_csv(data_root/'compas/compas.csv')
    expected = predictor.predict(raw, [[.5, .5]])
    raw['is_recid'] = -1
    raw['score_text'] = 'N/A'
    raw['days_b_screening_arrest'] = 100
    actual = predictor.predict(raw, [[.5, .5]])
    np.testing.assert_array_equal(actual['logits'], expected['logits'])
    assert actual['logits'].shape[1] == len(raw)
    assert not predictor.metadata['prediction_cohort_filter']
    minimal = raw[predictor.metadata['raw_columns']]
    np.testing.assert_array_equal(predictor.predict(minimal, [[.5, .5]])['logits'], expected['logits'])
