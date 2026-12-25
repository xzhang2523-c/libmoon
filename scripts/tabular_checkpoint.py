"""Whole-scheme checkpoints for deterministic tabular experiment continuation."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from scripts.tabular_training import initialized_network,parameter_digest


def array_identity(value):
    array=value.detach().cpu().numpy() if isinstance(value,torch.Tensor) else np.asarray(value)
    array=np.ascontiguousarray(array)
    return dict(shape=list(array.shape),dtype=str(array.dtype),sha256=hashlib.sha256(array.tobytes()).hexdigest())


def dataset_identity(dataset):
    return dict(split=dataset.split,features=array_identity(dataset.x),labels=array_identity(dataset.y),
                groups=array_identity(dataset.s),row_indices=array_identity(dataset.row_indices),
                feature_names=[str(name) for name in dataset.feature_names])


def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


def save_checkpoint(folder,models,optimizers,*,epoch_completed,seed,batch_size,scheme,preferences,data_identity,protocol_digest):
    if type(epoch_completed) is not int or epoch_completed<0:raise ValueError('Nonnegative completed epoch required')
    prefs=np.asarray(preferences,dtype=float)
    if prefs.ndim!=2 or prefs.shape[1]!=2 or not len(prefs) or not np.isfinite(prefs).all() or np.any(prefs<=0) or not np.allclose(prefs.sum(1),1):
        raise ValueError('Positive simplex preference matrix required')
    expected=1 if scheme=='preference_conditioned' else len(prefs) if scheme=='independent_fixed_preference_bank' else None
    if expected is None or len(models)!=expected or len(optimizers)!=expected:raise ValueError('Complete scheme model/optimizer set required')
    if set(data_identity)!={'train','val'}:raise ValueError('Checkpoint must bind train and validation identities')
    if any(data_identity[k]['split']!=k for k in data_identity):raise ValueError('Dataset identity split mismatch')
    dimensions={model.base_model.f[0].in_features for model in models}
    if len(dimensions)!=1:raise ValueError('Model input dimensions differ')
    for model,optimizer in zip(models,optimizers):
        if not isinstance(optimizer,torch.optim.Adam) or len(optimizer.param_groups)!=1:raise ValueError('Single-group Adam required')
        actual=optimizer.param_groups[0]['params']
        if [id(p) for p in actual]!=[id(p) for p in model.parameters()]:raise ValueError('Optimizer parameters do not belong to the paired model')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    metadata=dict(schema_version=1,epoch_completed=epoch_completed,seed=seed,batch_size=batch_size,scheme=scheme,
                  preferences=prefs.tolist(),data_identity=data_identity,protocol_digest=protocol_digest,
                  input_dim=next(iter(dimensions)),architecture='M1_rank5',models=[])
    for index,(model,optimizer) in enumerate(zip(models,optimizers)):
        name=f'model-{index:02d}.pt';path=folder/name
        state=dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(optimizer.state_dict()))
        torch.save(state,path)
        metadata['models'].append(dict(file=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                       parameter_sha256=parameter_digest(model),
                                       parameter_names=[name for name,_ in model.named_parameters()],
                                       learning_rate=optimizer.param_groups[0]['lr'],training_mode=model.training))
    raw=(json.dumps(metadata,indent=2,allow_nan=False)+'\n').encode('utf-8')
    (folder/'metadata.json').write_bytes(raw)
    # Commit marker is written last. A partially written directory is never
    # accepted and is not overwritten automatically after a crash.
    marker=dict(metadata_sha256=hashlib.sha256(raw).hexdigest(),status='complete')
    (folder/'COMPLETE.json').write_text(json.dumps(marker,indent=2)+'\n',encoding='utf-8')
    return metadata


def restore_checkpoint(folder,*,expected_protocol_digest,expected_data_identity,expected_training,device='cpu'):
    folder=Path(folder)
    if not (folder/'COMPLETE.json').is_file():raise ValueError('Incomplete checkpoint has no completion marker')
    marker=json.loads((folder/'COMPLETE.json').read_text())
    raw=(folder/'metadata.json').read_bytes()
    if marker.get('status')!='complete' or hashlib.sha256(raw).hexdigest()!=marker['metadata_sha256']:
        raise ValueError('Checkpoint metadata checksum mismatch')
    metadata=json.loads(raw)
    if metadata['schema_version']!=1 or metadata['architecture']!='M1_rank5':raise ValueError('Unsupported checkpoint format')
    if metadata['protocol_digest']!=expected_protocol_digest or metadata['data_identity']!=expected_data_identity:
        raise ValueError('Checkpoint protocol or dataset identity mismatch')
    if set(expected_training)!={'seed','epoch_completed','batch_size','scheme','preferences','learning_rate'}:
        raise ValueError('Complete expected training identity required')
    if any(metadata[k]!=v for k,v in expected_training.items() if k!='learning_rate'):
        raise ValueError('Checkpoint training identity mismatch')
    expected=1 if metadata['scheme']=='preference_conditioned' else len(metadata['preferences']) if metadata['scheme']=='independent_fixed_preference_bank' else None
    if expected is None or len(metadata['models'])!=expected:raise ValueError('Incomplete model bank')
    names=[m['file'] for m in metadata['models']]
    if len(set(names))!=len(names) or any(Path(n).name!=n for n in names):raise ValueError('Invalid checkpoint filenames')
    if {p.name for p in folder.iterdir()}!=set(names)|{'metadata.json','COMPLETE.json'}:raise ValueError('Unexpected or missing checkpoint files')
    # Verify the entire bank before deserializing any component.
    for item in metadata['models']:
        if item['learning_rate']!=expected_training['learning_rate']:raise ValueError('Checkpoint learning rate mismatch')
        if hashlib.sha256((folder/item['file']).read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Checkpoint weight/state checksum mismatch')
    models=[];optimizers=[]
    for item in metadata['models']:
        model=initialized_network(metadata['input_dim'],metadata['seed'],device=device)
        if [name for name,_ in model.named_parameters()]!=item['parameter_names']:raise ValueError('Checkpoint parameter order changed')
        state=torch.load(folder/item['file'],map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'],strict=True)
        if parameter_digest(model)!=item['parameter_sha256']:raise ValueError('Loaded parameter identity mismatch')
        optimizer=torch.optim.Adam(model.parameters(),lr=item['learning_rate'])
        optimizer.load_state_dict(state['optimizer'])
        if len(optimizer.param_groups)!=1 or optimizer.param_groups[0]['lr']!=item['learning_rate']:
            raise ValueError('Optimizer state configuration mismatch')
        model.train(item['training_mode'])
        models.append(model);optimizers.append(optimizer)
    return models,optimizers,metadata
