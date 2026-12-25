"""Reconstruct local dataset values from pinned UCI downloads; never replace repository data."""
from pathlib import Path
import sys
import json
import hashlib
import urllib.request
import io
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

ARTIFACTS={
    'adult.zip':('https://archive.ics.uci.edu/static/public/2/adult.zip','7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb'),
    'credit.zip':('https://archive.ics.uci.edu/static/public/350/default%2Bof%2Bcredit%2Bcard%2Bclients.zip','56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602'),
}
# Exact bytes inspected on 2026-09-26; reject source changes instead of overwriting a pin.
XLRD_SHA='ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9'
ADULT_COLUMNS=['age','workclass','fnlwgt','education','educational-num','marital-status',
    'occupation','relationship','race','gender','capital-gain','capital-loss','hours-per-week','native-country','income']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(path,url,digest):
    if not path.exists():
        payload=urllib.request.urlopen(url,timeout=60).read()
        if hashlib.sha256(payload).hexdigest()!=digest:raise ValueError('Upstream artifact changed')
        path.write_bytes(payload)
    if sha(path)!=digest:raise ValueError(f'Cached artifact differs: {path.name}')


def main():
    cache=ROOT/'reports/data-provenance';cache.mkdir(parents=True,exist_ok=True)
    out=ROOT/'docs/validation/data-provenance';out.mkdir(parents=True,exist_ok=True)
    for name,(url,digest) in ARTIFACTS.items():fetch(cache/name,url,digest)
    wheel=cache/'xlrd-2.0.2-py2.py3-none-any.whl'
    if not wheel.exists():
        metadata=json.loads(urllib.request.urlopen('https://pypi.org/pypi/xlrd/2.0.2/json',timeout=60).read())
        asset=next(f for f in metadata['urls'] if f['filename']==wheel.name)
        assert asset['digests']['sha256']==XLRD_SHA
        fetch(wheel,asset['url'],XLRD_SHA)
    assert sha(wheel)==XLRD_SHA
    sys.path.insert(0,str(wheel))
    with zipfile.ZipFile(cache/'adult.zip') as z:
        train=pd.read_csv(io.BytesIO(z.read('adult.data')),names=ADULT_COLUMNS,skipinitialspace=True,dtype=str,keep_default_na=False)
        test=pd.read_csv(io.BytesIO(z.read('adult.test')),names=ADULT_COLUMNS,skipinitialspace=True,skiprows=1,dtype=str,keep_default_na=False)
        test['income']=test['income'].str.removesuffix('.')
        adult=pd.concat([test,train],ignore_index=True)
    with zipfile.ZipFile(cache/'credit.zip') as z:
        credit=pd.read_excel(io.BytesIO(z.read('default of credit card clients.xls')),header=1,engine='xlrd')
        credit=credit.rename(columns={'default payment next month':'default.payment.next.month'})
        assert np.array_equal(credit.to_numpy(),credit.to_numpy().astype(np.int64))
        credit=credit.astype('int64')
    from libmoon.problem.mtl.loaders.adult_loader import load_dataset as adult_loader
    from libmoon.problem.mtl.loaders.credit_loader import load_dataset as credit_loader
    from libmoon.problem.mtl.loaders.tabular import encode_features,split_indices
    reports={}
    design=json.loads((ROOT/'docs/evaluation_protocol.json').read_text())
    for name,reconstructed,loader,group in [('adult',adult,adult_loader,'gender'),('credit',credit,credit_loader,'SEX')]:
        local=ROOT/'libmoon/problem/mtl/mtl_data'/name/(name+'.csv')
        digest=sha(local)
        assert digest==next(d['sha256'] for d in design['tabular']['datasets'] if d['id']==name)
        original=pd.read_csv(local,dtype=str,keep_default_na=False) if name=='adult' else pd.read_csv(local)
        assert list(original.columns)==list(reconstructed.columns)
        assert np.array_equal(original.to_numpy(),reconstructed.to_numpy())
        target=cache/'reconstructed'/name/(name+'.csv');target.parent.mkdir(parents=True,exist_ok=True)
        reconstructed.to_csv(target,index=False,lineterminator='\n')
        frame,y,g=loader(local,group,return_frame=True)
        rebuilt,ry,rg=loader(target,group,return_frame=True)
        pd.testing.assert_frame_equal(frame,rebuilt,check_dtype=False)
        np.testing.assert_array_equal(y,ry);np.testing.assert_array_equal(g,rg)
        features,preprocessor,indices=encode_features(frame)
        # A separate reconstruction must produce exactly the same fitted feature matrix.
        other,_,other_indices=encode_features(rebuilt)
        np.testing.assert_array_equal(features,other)
        support={}
        for split,idx in indices.items():
            np.testing.assert_array_equal(idx,split_indices(len(frame))[split])
            np.testing.assert_array_equal(idx,other_indices[split])
            support[split]={f'label{label}_group{sex}':int(((y[idx]==label)&(g[idx]==sex)).sum())
                            for label in [0,1] for sex in [0,1]}
            assert min(support[split].values())>0
        assert sha(local)==digest
        np.savez_compressed(cache/f'{name}-split-indices.npz',**indices)
        reports[name]=dict(rows=len(original),columns=len(original.columns),local_sha256=digest,
            reconstructed_sha256=sha(target),all_values_and_row_order_equal=True,
            prepared_feature_values_labels_groups_equal=True,encoded_features_bitwise_equal=True,
            raw_numeric_dtype_differences=[c for c in original.columns if original[c].dtype!=reconstructed[c].dtype],
            encoded_shape=list(features.shape),encoded_float64_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
            feature_names=preprocessor.get_feature_names_out().tolist(),split_support=support,
            split_indices_sha256=sha(cache/f'{name}-split-indices.npz'),
            id_in_current_features='ID' in frame.columns,
            transformation='UCI adult.test then adult.data; skip test comment, remove label period; rename sex to gender and education-num to educational-num'
                if name=='adult' else 'Read XLS header row 2; rename outcome column; integral numeric values preserved')
    result=dict(datasets=reports,source_artifacts={k:dict(url=u,sha256=h) for k,(u,h) in ARTIFACTS.items()},
        xlrd_wheel_sha256=XLRD_SHA,source_checked_date='2026-09-26',
        predictions_computed=False,training_executed=False,repository_data_unchanged=True,
        script_sha256=sha(Path(__file__)))
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({name:{k:v for k,v in item.items() if k not in ['feature_names','split_support']} for name,item in reports.items()},indent=2))


if __name__=='__main__':main()
