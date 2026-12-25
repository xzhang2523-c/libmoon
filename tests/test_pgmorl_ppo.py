import importlib.util

import numpy as np
import pytest
import torch

from libmoon.solver.morl.pgmorl_ppo import PGMorlActorCritic, PGMorlPPO, evaluate_policy
from libmoon.solver.morl.policy_metrics import policy_set_metrics


@pytest.mark.parametrize('obs,low,high,obj',[(17,[-1.]*6,[1.]*6,2),(11,[-2.,-2.,-4.],[2.,2.,4.],3)])
def test_physical_action_density_and_vector_critic(obs,low,high,obj):
    model=PGMorlActorCritic(obs,low,high,obj)
    observations=torch.zeros(2,obs);latent=torch.linspace(-.7,.7,len(low)).expand(2,-1)
    assert model.critic(observations).shape==(2,obj)
    actions=model.action(latent)
    distribution=torch.distributions.TransformedDistribution(model.distribution(observations),[
        torch.distributions.transforms.TanhTransform(cache_size=1),
        torch.distributions.transforms.AffineTransform(model.action_bias,model.action_scale)])
    torch.testing.assert_close(model.log_probability(observations,latent),distribution.log_prob(actions).sum(-1),atol=2e-6,rtol=2e-5)
    assert torch.all(actions>=torch.tensor(low)) and torch.all(actions<=torch.tensor(high))


def test_policy_set_metric_direction_reference_and_degenerate_front():
    report=policy_set_metrics([[1.,3.],[2.,2.],[3.,1.],[1.,3.]],reference=[0.,0.])
    assert report['hypervolume']==pytest.approx(6.) and report['sparsity']==pytest.approx(2.)
    assert report['unique_vectors']==3 and report['nondominated_count']==3
    # Two 3D boxes: 1*2*2 + 2*1*2 - 1*1*2 = 6.
    assert policy_set_metrics([[1.,2.,2.],[2.,1.,2.]],reference=[0.,0.,0.])['hypervolume']==pytest.approx(6.)
    collapsed=policy_set_metrics([[-1.,-2.],[-2.,-3.]],reference=[0.,0.])
    assert collapsed['hypervolume']==0. and collapsed['sparsity'] is None


@pytest.mark.skipif(importlib.util.find_spec('mujoco') is None or importlib.util.find_spec('gymnasium') is None,
                    reason='optional morl extra')
def test_three_objective_restore_budget_and_evaluation_randomness(tmp_path):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    trainer=PGMorlPPO('MO-Hopper-v3',[1/3]*3,209,transition_budget=32,n_envs=1,
        rollout_steps=16,ppo_epochs=1,minibatch_size=16)
    restored=None
    try:
        trainer.update();checkpoint=trainer.save(tmp_path/'prefix.pt')
        restored=PGMorlPPO.load(checkpoint)
        trainer.update();restored.update()
        def _same(x,y):
            if isinstance(x,torch.Tensor):return isinstance(y,torch.Tensor) and torch.equal(x,y)
            if isinstance(x,dict):return x.keys()==y.keys() and all(_same(x[k],y[k]) for k in x)
            if isinstance(x,list):return len(x)==len(y) and all(_same(a,b) for a,b in zip(x,y))
            return x==y
        a,b=trainer.state_dict(),restored.state_dict();a.pop('history');b.pop('history')
        assert _same(a,b)
        with pytest.raises(ValueError,match='budget exhausted'):trainer.update()
        policy=trainer.export_policy(tmp_path/'policy.pt')
        stochastic=evaluate_policy(policy,episodes=2,reset_seed=10023,action_seed=20023)
        mean=evaluate_policy(policy,episodes=2,reset_seed=10023,mode='mean')
        assert stochastic['action_trajectory_sha256'][0]!=stochastic['action_trajectory_sha256'][1]
        assert mean['episode_vector_returns'][0]==mean['episode_vector_returns'][1]
        assert mean['action_trajectory_sha256'][0]==mean['action_trajectory_sha256'][1]
        assert stochastic['training_updates']==0 and stochastic['training_transitions']==32
    finally:
        trainer.close()
        if restored is not None:restored.close()
