from types import SimpleNamespace
import numpy as np
import pytest
import torch

from libmoon.problem.mtl.objectives import BinaryCrossEntropyLoss,DEOHyperbolicTangentRelaxation
from scripts.tabular_training import initialized_network,epoch_schedule,parameter_digest,train_epoch


def data():
    return SimpleNamespace(x=torch.tensor(np.random.default_rng(73).normal(size=(17,6)),dtype=torch.float32),
                           y=torch.tensor([i%2 for i in range(17)],dtype=torch.float32),
                           s=torch.tensor([(i//2)%2 for i in range(17)]),row_indices=np.arange(17)+1000)


def test_complete_architecture_identical_initialization_without_global_rng_changes():
    before=torch.random.get_rng_state().clone()
    first=initialized_network(6,73);second=initialized_network(6,73)
    assert torch.equal(before,torch.random.get_rng_state())
    assert parameter_digest(first)==parameter_digest(second)
    assert first.base_model.f[0].weight.shape==(128,6)
    assert first.base_model.f[2].weight.shape==(128,128)
    assert first.free_rank==5 and first.A2.shape==(128,5)
    assert parameter_digest(initialized_network(6,74))!=parameter_digest(first)
    torch.set_default_dtype(torch.float64)
    try:
        third=initialized_network(6,73)
        assert torch.get_default_dtype()==torch.float64
        assert parameter_digest(third)==parameter_digest(first)
    finally:
        torch.set_default_dtype(torch.float32)


def test_shuffle_independent_of_preference_stream_and_global_random_state():
    batches,prefs=epoch_schedule(17,6,73,0)
    np.random.seed(11);np.random.random(1000);torch.rand(100)
    again,again_prefs=epoch_schedule(17,6,73,0)
    np.testing.assert_array_equal(np.concatenate(batches),np.concatenate(again))
    np.testing.assert_array_equal(prefs,again_prefs)
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)),np.arange(17))
    assert [len(b) for b in batches]==[6,6,5]
    assert not np.array_equal(np.concatenate(batches),np.concatenate(epoch_schedule(17,6,73,1)[0]))


def test_paired_complete_network_training_records_same_data_order():
    dataset=data();objectives=[BinaryCrossEntropyLoss(),DEOHyperbolicTangentRelaxation()]
    records=[]
    for fixed in [None,[.2,.8],[.8,.2]]:
        model=initialized_network(6,73)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        records.append(train_epoch(model,optimizer,dataset,objectives,seed=73,epoch=0,batch_size=6,fixed_preference=fixed))
    for record in records:
        assert record['training_examples']==17 and record['optimizer_updates']==record['backward_calls']==3
        np.testing.assert_array_equal(record['row_indices'],records[0]['row_indices'])
        np.testing.assert_allclose(record['scalar_losses'],np.max(record['objectives']/record['preferences'],axis=1),rtol=1e-6)
    np.testing.assert_allclose(records[1]['preferences'],[[.2,.8]]*3)
    np.testing.assert_allclose(records[2]['preferences'],[[.8,.2]]*3)
    assert len({r['parameter_sha256'] for r in records})>1


def test_repeated_training_reproduces_weights_and_adam_state():
    outputs=[]
    for _ in range(2):
        model=initialized_network(6,73);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        for epoch in range(2):
            train_epoch(model,optimizer,data(),[BinaryCrossEntropyLoss(),DEOHyperbolicTangentRelaxation()],
                        seed=73,epoch=epoch,batch_size=6)
        outputs.append((parameter_digest(model),optimizer.state_dict()))
    assert outputs[0][0]==outputs[1][0]
    for index in outputs[0][1]['state']:
        for key,value in outputs[0][1]['state'][index].items():
            assert torch.equal(value,outputs[1][1]['state'][index][key])


@pytest.mark.parametrize('pref',[[0,1],[-1,2],[.2,.2],[float('nan'),.5],[1]])
def test_invalid_fixed_preferences_rejected_before_update(pref):
    model=initialized_network(6,73);before=parameter_digest(model)
    with pytest.raises(ValueError):
        train_epoch(model,torch.optim.Adam(model.parameters()),data(),
                    [BinaryCrossEntropyLoss(),DEOHyperbolicTangentRelaxation()],
                    seed=73,epoch=0,batch_size=6,fixed_preference=pref)
    assert parameter_digest(model)==before
