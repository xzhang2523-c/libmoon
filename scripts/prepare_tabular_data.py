"""Verify real Adult/Credit data identities for the tabular execution protocol.

Reads split features/labels/groups but never trains or produces test predictions.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import importlib.metadata
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from libmoon.util.mtl import get_dataset
from scripts.tabular_checkpoint import dataset_identity,array_identity
from scripts.tabular_training import initialized_network


def inspect_splits(splits,expected_rows,*,exclude_id=False):
    if set(splits)!={'train','val','test'}:raise ValueError('Three declared splits required')
    all_rows=[];names=None;report={}
    for split,dataset in splits.items():
        if dataset.split!=split:raise ValueError('Split identity mismatch')
        row=np.asarray(dataset.row_indices)
        if row.ndim!=1 or row.dtype.kind not in 'iu' or len(set(row.tolist()))!=len(row):raise ValueError('Nonunique or invalid row identities')
        if len(dataset.x)!=len(row) or len(dataset.y)!=len(row) or len(dataset.s)!=len(row):raise ValueError('Misaligned split arrays')
        current=[str(n) for n in dataset.feature_names]
        if len(current)!=dataset.x.shape[1] or names is not None and names!=current:raise ValueError('Feature definitions differ across splits')
        names=current
        if exclude_id and ('ID' in dataset.raw_feature_names or 'numeric__ID' in current):raise ValueError('Credit baseline still includes ID')
        labels=dataset.y.numpy();groups=dataset.s.numpy()
        if not np.isin(labels,[0,1]).all() or not np.isin(groups,[0,1]).all():raise ValueError('Binary labels/groups required')
        if not np.isfinite(dataset.x.numpy()).all():raise ValueError('Nonfinite features')
        support={f'y{y}_g{g}':int(((labels==y)&(groups==g)).sum()) for y in [0,1] for g in [0,1]}
        report[split]=dict(rows=len(row),identity=dataset_identity(dataset),label_group_support=support,
                           all_conditional_denominators_positive=all(support.values()))
        all_rows.extend(row.tolist())
    if len(all_rows)!=expected_rows or sorted(all_rows)!=list(range(expected_rows)):
        raise ValueError('Splits overlap or do not cover the original CSV rows exactly')
    return dict(feature_count=len(names),splits=report,disjoint_complete_row_partition=True)


def prepare(data_root,output):
    design=json.loads((ROOT/'docs/evaluation_protocol.json').read_text())['tabular']
    provenance=json.loads((ROOT/'docs/validation/data-provenance/audit.json').read_text())['datasets']
    result=dict(status='data_verified_training_not_started',datasets={},test_predictions_produced=False,
                historical_test_use='Earlier diagnostic workflows used this test split; it is not a never-seen blind test.',
                versions={n:importlib.metadata.version(n) for n in ['torch','numpy','pandas','scikit-learn']})
    for item in design['datasets']:
        name=item['id'];path=Path(data_root)/name/f'{name}.csv'
        raw_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        if raw_hash!=item['sha256'] or raw_hash!=provenance[name]['local_sha256']:
            raise ValueError(f'Raw CSV identity changed: {name}')
        kwargs=dict(data_root=data_root)
        if name=='credit':kwargs['credit_features']='baseline'
        splits={s:get_dataset(name,type=s,**kwargs) for s in ['train','val','test']}
        record=inspect_splits(splits,provenance[name]['rows'],exclude_id=name=='credit')
        if record['feature_count']!={'adult':87,'credit':88}[name]:raise ValueError('Unexpected integrated feature dimension')
        # All loaders must use the same training-fitted scaling state, even
        # though they are independently constructed for each split.
        fitted={s:dict(mean=array_identity(d.preprocessor[-1].mean_),scale=array_identity(d.preprocessor[-1].scale_)) for s,d in splits.items()}
        if any(v!=fitted['train'] for v in fitted.values()):raise ValueError('Split preprocessing state differs')
        model=initialized_network(record['feature_count'],73)
        parameters=sum(p.numel() for p in model.parameters())
        record.update(raw_csv_sha256=raw_hash,feature_profile='baseline_no_id' if name=='credit' else 'existing_adult',
                      source_mapping_audit_sha256=hashlib.sha256((ROOT/'docs/validation/data-provenance/audit.json').read_bytes()).hexdigest(),
                      fitted_scaler_identity=fitted['train'],parameters_per_network=parameters,parameters_in_11_network_bank=11*parameters,
                      train_batches_per_epoch=int(np.ceil(len(splits['train'])/design['batch_size'])),
                      validation_forward_rows_per_epoch=11*len(splits['val']),
                      positive_label='income >50K' if name=='adult' else 'payment default next month',
                      sensitive_encoding={'Male':0,'Female':1} if name=='adult' else {'SEX=1':0,'SEX=2':1})
        result['datasets'][name]=record
    source_names=['scripts/prepare_tabular_data.py','scripts/tabular_checkpoint.py','scripts/tabular_training.py',
                  'libmoon/problem/mtl/loaders/tabular.py','libmoon/problem/mtl/loaders/adult_loader.py',
                  'libmoon/problem/mtl/loaders/credit_loader.py','libmoon/util/mtl.py']
    result['source_sha256']={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in source_names}
    output=Path(output)
    if output.exists():raise FileExistsError('Retain earlier data preflight; use a new output path')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'libmoon/problem/mtl/mtl_data')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/tabular-data-preflight.json')
    args=parser.parse_args();result=prepare(args.data_root,args.output)
    print(json.dumps({name:{'features':d['feature_count'],'split_rows':{s:v['rows'] for s,v in d['splits'].items()},
                            'parameters':d['parameters_per_network'],'train_batches':d['train_batches_per_epoch'],
                            'all_group_denominators_positive':all(v['all_conditional_denominators_positive'] for v in d['splits'].values())}
                      for name,d in result['datasets'].items()},indent=2))
