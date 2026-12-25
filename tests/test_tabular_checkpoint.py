from types import SimpleNamespace
import copy
import numpy as np
import pytest
import torch
from scripts.tabular_training import initialized_network,train_epoch,parameter_digest
from scripts.tabular_checkpoint import dataset_identity,save_checkpoint,restore_checkpoint
from libmoon.problem.mtl.objectives import BinaryCrossEntropyLoss,DEOHyperbolicTangentRelaxation


def fixture(bank=False):
    dataset=SimpleNamespace(split='train',x=torch.arange(24,dtype=torch.float32).reshape(8,3)/24,
                            y=torch.tensor([0,1]*4),s=torch.tensor([0,0,1,1]*2),
                            row_indices=np.arange(8),feature_names=['a','b','c'])
    val=copy.copy(dataset);val.split='val';val.row_indices=np.arange(8)+100
    data={'train':dataset_identity(dataset),'val':dataset_identity(val)}
    prefs=[[.2,.8],[.8,.2]]
    scheme='independent_fixed_preference_bank' if bank else 'preference_conditioned'
    expected=dict(seed=73,epoch_completed=1,batch_size=4,scheme=scheme,preferences=prefs,learning_rate=.001)
    models=[initialized_network(3,73) for _ in range(2 if bank else 1)]
    optimizers=[torch.optim.Adam(m.parameters(),lr=.001) for m in models]
    return dataset,data,expected,models,optimizers


def epoch(dataset,expected,models,optimizers,index):
    for i,(model,opt) in enumerate(zip(models,optimizers)):
        train_epoch(model,opt,dataset,[BinaryCrossEntropyLoss(),DEOHyperbolicTangentRelaxation()],
                    seed=73,epoch=index,batch_size=4,
                    fixed_preference=expected['preferences'][i] if len(models)>1 else None)


def save(folder,data,expected,models,optimizers):
    return save_checkpoint(folder,models,optimizers,**{k:v for k,v in expected.items() if k!='learning_rate'},
                           data_identity=data,protocol_digest='fixture-protocol')


def restore(folder,data,expected):
    return restore_checkpoint(folder,expected_protocol_digest='fixture-protocol',expected_data_identity=data,
                              expected_training=expected)


@pytest.mark.parametrize('bank',[False,True])
def test_complete_checkpoint_continues_bitwise_with_adam(tmp_path,bank):
    dataset,data,expected,models,optimizers=fixture(bank)
    epoch(dataset,expected,models,optimizers,0)
    save(tmp_path/'checkpoint',data,expected,models,optimizers)
    resumed,resumed_opt,metadata=restore(tmp_path/'checkpoint',data,expected)
    assert metadata['epoch_completed']==1
    epoch(dataset,expected,models,optimizers,1)
    epoch(dataset,expected,resumed,resumed_opt,1)
    for original,actual,old_opt,new_opt in zip(models,resumed,optimizers,resumed_opt):
        assert parameter_digest(original)==parameter_digest(actual)
        for index,state in old_opt.state_dict()['state'].items():
            for name,value in state.items():
                assert torch.equal(value,new_opt.state_dict()['state'][index][name])
    with pytest.raises(FileExistsError):save(tmp_path/'checkpoint',data,expected,models,optimizers)


@pytest.mark.parametrize('damage',['weights','missing_model','incomplete','metadata','data','seed','epoch','lr'])
def test_wrong_or_damaged_checkpoint_is_rejected(tmp_path,damage):
    _,data,expected,models,optimizers=fixture(True)
    folder=tmp_path/'checkpoint';save(folder,data,expected,models,optimizers)
    if damage=='weights':
        file=folder/'model-00.pt';file.write_bytes(file.read_bytes()+b'corrupt')
    elif damage=='missing_model':(folder/'model-01.pt').unlink()
    elif damage=='incomplete':(folder/'COMPLETE.json').unlink()
    elif damage=='metadata':
        file=folder/'metadata.json';file.write_bytes(file.read_bytes()+b' ')
    elif damage=='data':data['train']['features']['sha256']='different'
    elif damage=='seed':expected['seed']=74
    elif damage=='epoch':expected['epoch_completed']=2
    else:expected['learning_rate']=.003
    with pytest.raises(ValueError):restore(folder,data,expected)


def test_optimizer_from_another_model_is_rejected_before_write(tmp_path):
    _,data,expected,models,optimizers=fixture(True)
    with pytest.raises(ValueError,match='paired model'):
        save(tmp_path/'checkpoint',data,expected,models,list(reversed(optimizers)))
    assert not (tmp_path/'checkpoint').exists()
