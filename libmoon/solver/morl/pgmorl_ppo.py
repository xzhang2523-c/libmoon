"""Fixed-preference PPO for explicitly named source-task migrations.

Reuses the vector GAE, clipped objective and exclusive saves from the preserved
Swimmer implementation. Physical actions include the source actuator ranges.
This is an independent PPO application, not the full PG-MORL population method.
"""
import copy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from libmoon.problem.morl.pgmorl import environment_contract, make_pgmorl
from libmoon.solver.morl.ppo import _cpu, _save, clipped_policy_loss, vector_gae

SUPPORTED_ENVIRONMENTS=('MO-HalfCheetah-v2','MO-Hopper-v3','MO-Ant-v2','MO-Walker2d-v2',
                        'MO-Hopper-v2','MO-Humanoid-v2','MO-Swimmer-v2')
CHECKPOINT_SCHEMA='libmoon.pgmorl.preference_ppo.boundary.v1'
POLICY_SCHEMA='libmoon.pgmorl.policy.v1'


def _runtime(contract):
    from libmoon.problem.morl import pgmorl
    from libmoon.solver.morl import ppo
    files=[Path(__file__),Path(pgmorl.__file__),Path(ppo.__file__)]
    return dict(versions={k:importlib.metadata.version(k) for k in ('gymnasium','mujoco','numpy','torch')},
        xml_sha256=contract['xml_sha256'],
        implementation={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


class PGMorlActorCritic(nn.Module):
    def __init__(self,observation_dimension,action_low,action_high,objective_dimension,hidden=64):
        super().__init__()
        low=torch.tensor(action_low,dtype=torch.float32);high=torch.tensor(action_high,dtype=torch.float32)
        if low.ndim!=1 or low.shape!=high.shape or not torch.isfinite(low).all() or not torch.isfinite(high).all() or not (high>low).all():
            raise ValueError('Finite ordered actuator bounds required')
        self.actor=nn.Sequential(nn.Linear(observation_dimension,hidden),nn.Tanh(),
            nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,len(low)))
        self.critic=nn.Sequential(nn.Linear(observation_dimension,hidden),nn.Tanh(),
            nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,objective_dimension))
        self.log_std=nn.Parameter(torch.full((len(low),),-.5))
        self.register_buffer('action_scale',(high-low)/2)
        self.register_buffer('action_bias',(high+low)/2)

    def distribution(self,observations):
        mean=self.actor(observations)
        return torch.distributions.Normal(mean,self.log_std.exp().expand_as(mean))

    def action(self,latent):
        return self.action_bias+self.action_scale*latent.tanh()

    def log_probability(self,observations,latent):
        correction=2*(math.log(2)-latent-nn.functional.softplus(-2*latent))
        return (self.distribution(observations).log_prob(latent)-correction-self.action_scale.log()).sum(-1)


class PGMorlPPO:
    """Fixed finite transition budget, resumable at complete rollout boundaries."""
    def __init__(self,environment,preference,seed=209,*,device='cpu',transition_budget=4096,
                 n_envs=2,rollout_steps=256,ppo_epochs=4,minibatch_size=64,hidden=64,
                 gamma=.99,gae_lambda=.95,clip=.2,learning_rate=3e-4,
                 value_coefficient=.5,entropy_coefficient=0.,max_grad_norm=.5):
        if environment not in SUPPORTED_ENVIRONMENTS:raise ValueError('Select a supported source-task environment')
        self.contract=environment_contract(environment)
        self.n_obj=len(self.contract['objectives'])
        self.n_obs=self.contract['observation_dimension'];self.n_act=self.contract['action_dimension']
        pref=np.asarray(preference,dtype=np.float64)
        if pref.shape!=(self.n_obj,) or not np.isfinite(pref).all() or (pref<=0).any() or abs(pref.sum()-1)>1e-8:
            raise ValueError('Positive simplex preference of the environment objective dimension required')
        for name,value in [('n_envs',n_envs),('rollout_steps',rollout_steps),('ppo_epochs',ppo_epochs),
            ('minibatch_size',minibatch_size),('hidden',hidden),('transition_budget',transition_budget)]:
            if type(value) is not int or value<1:raise ValueError(name)
        if type(seed) is not int or not 0<=seed<2**32-n_envs:raise ValueError('uint32 seed required')
        if n_envs*rollout_steps<2 or transition_budget%(n_envs*rollout_steps):
            raise ValueError('Transition budget must contain complete rollout batches')
        if any(not np.isfinite(v) or not 0<v<1 for v in (gamma,gae_lambda,clip)):
            raise ValueError('Invalid PPO discount/lambda/clip')
        if not np.isfinite([learning_rate,value_coefficient,entropy_coefficient,max_grad_norm]).all() or learning_rate<=0 or value_coefficient<0 or entropy_coefficient<0 or max_grad_norm<=0:
            raise ValueError('Invalid optimizer/loss coefficient')
        self.device=torch.device(device)
        if self.device.type not in ('cpu','cuda'):raise ValueError('CPU or CUDA required')
        self.config=dict(environment=environment,preference=pref.tolist(),seed=seed,transition_budget=transition_budget,
            n_envs=n_envs,rollout_steps=rollout_steps,ppo_epochs=ppo_epochs,minibatch_size=minibatch_size,
            hidden=hidden,gamma=gamma,gae_lambda=gae_lambda,clip=clip,learning_rate=learning_rate,
            value_coefficient=value_coefficient,entropy_coefficient=entropy_coefficient,max_grad_norm=max_grad_norm)
        self.envs=[]
        try:
            self.envs=[make_pgmorl(environment) for _ in range(n_envs)]
            low=self.envs[0].action_space.low.tolist();high=self.envs[0].action_space.high.tolist()
            self.model_spec=dict(observation_dimension=self.n_obs,action_low=low,action_high=high,
                objective_dimension=self.n_obj,hidden=hidden)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed);self.model=PGMorlActorCritic(**self.model_spec)
            self.model.to(self.device)
            self.optimizer=torch.optim.Adam(self.model.parameters(),lr=learning_rate,eps=1e-5)
            self.generator=torch.Generator(device='cpu').manual_seed(seed)
            self.preference=torch.tensor(pref,dtype=torch.float32,device=self.device)
            self.observations=np.stack([env.reset(seed=seed+i)[0] for i,env in enumerate(self.envs)])
            self.partial_returns=np.zeros((n_envs,self.n_obj))
            self.runtime=_runtime(self.contract)
            self.updates=self.transitions=self.optimizer_steps=self.episodes=0
            self.history=[];self._boundary=True
        except Exception:
            self.close();raise

    def _tensor(self,value):return torch.as_tensor(value,dtype=torch.float32,device=self.device)

    def update(self):
        if not self._boundary:raise RuntimeError('Load a complete checkpoint after an interrupted update')
        c=self.config;count=c['n_envs']*c['rollout_steps']
        if self.transitions+count>c['transition_budget']:raise ValueError('Original transition budget exhausted')
        self._boundary=False
        obs_list,latents,logs,values,next_values,rewards,terminals,endings=([] for _ in range(8))
        completed=[];environment_seconds=0.
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        started=time.perf_counter()
        with torch.no_grad():
            for _ in range(c['rollout_steps']):
                obs=self._tensor(self.observations);distribution=self.model.distribution(obs)
                noise=torch.randn((len(self.envs),self.n_act),generator=self.generator).to(self.device)
                latent=distribution.mean+distribution.scale*noise
                actions=self.model.action(latent).cpu().numpy()
                tick=time.perf_counter();outputs=[env.step(action) for env,action in zip(self.envs,actions)]
                environment_seconds+=time.perf_counter()-tick
                following=np.stack([x[0] for x in outputs]);reward=np.stack([x[1] for x in outputs])
                terminated=np.asarray([x[2] for x in outputs]);ended=terminated|np.asarray([x[3] for x in outputs])
                if not np.isfinite(following).all() or not np.isfinite(reward).all():raise FloatingPointError('Nonfinite rollout')
                obs_list.append(obs);latents.append(latent);logs.append(self.model.log_probability(obs,latent))
                values.append(self.model.critic(obs));next_values.append(self.model.critic(self._tensor(following)))
                rewards.append(self._tensor(reward));terminals.append(torch.as_tensor(terminated,device=self.device))
                endings.append(torch.as_tensor(ended,device=self.device))
                self.partial_returns+=reward;self.observations=following
                for i in np.flatnonzero(ended):
                    completed.append(self.partial_returns[i].tolist());self.partial_returns[i]=0;self.episodes+=1
                    tick=time.perf_counter();self.observations[i]=self.envs[i].reset()[0]
                    environment_seconds+=time.perf_counter()-tick
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        sampling_seconds=time.perf_counter()-started;started=time.perf_counter()
        advantages,returns=vector_gae(torch.stack(rewards),torch.stack(values),torch.stack(next_values),
            torch.stack(terminals),torch.stack(endings),c['gamma'],c['gae_lambda'])
        scalar=advantages.reshape(-1,self.n_obj)@self.preference
        scalar=(scalar-scalar.mean())/(scalar.std(unbiased=False)+1e-8)
        observations=torch.stack(obs_list).reshape(-1,self.n_obs)
        latent=torch.stack(latents).reshape(-1,self.n_act);old_logs=torch.stack(logs).reshape(-1)
        targets=returns.reshape(-1,self.n_obj)
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        advantage_seconds=time.perf_counter()-started;started=time.perf_counter();losses=[]
        before=self.optimizer_steps
        for _ in range(c['ppo_epochs']):
            order=torch.randperm(len(observations),generator=self.generator).to(self.device)
            for indices in order.split(c['minibatch_size']):
                ratio=self.model.log_probability(observations[indices],latent[indices])-old_logs[indices]
                policy_loss=clipped_policy_loss(ratio,scalar[indices,None],scalar.new_ones(1),c['clip'])
                value_loss=.5*(self.model.critic(observations[indices])-targets[indices]).square().mean()
                entropy=self.model.distribution(observations[indices]).entropy().sum(-1).mean()
                total=policy_loss+c['value_coefficient']*value_loss-c['entropy_coefficient']*entropy
                if not torch.isfinite(total):raise FloatingPointError('Nonfinite PPO loss')
                self.optimizer.zero_grad(set_to_none=True);total.backward()
                norm=nn.utils.clip_grad_norm_(self.model.parameters(),c['max_grad_norm'])
                if not torch.isfinite(norm):raise FloatingPointError('Nonfinite PPO gradient')
                self.optimizer.step();self.optimizer_steps+=1
                losses.append([float(policy_loss.detach()),float(value_loss.detach())])
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        optimization_seconds=time.perf_counter()-started
        if any(not torch.isfinite(v).all() for v in self.model.parameters()):raise FloatingPointError('Nonfinite model')
        self.updates+=1;self.transitions+=count
        row=dict(update=self.updates,transitions=self.transitions,optimizer_steps=self.optimizer_steps,
            new_optimizer_steps=self.optimizer_steps-before,completed_episodes=self.episodes,
            episode_vector_returns=completed,mean_step_vector_reward=torch.stack(rewards).mean((0,1)).cpu().tolist(),
            policy_loss=float(np.mean(losses,axis=0)[0]),value_loss=float(np.mean(losses,axis=0)[1]),
            sampling_seconds=sampling_seconds,environment_seconds=environment_seconds,
            rollout_inference_and_bookkeeping_seconds=sampling_seconds-environment_seconds,
            advantage_seconds=advantage_seconds,optimization_seconds=optimization_seconds,
            device=str(self.device),preference=c['preference'])
        self.history.append(row);self._boundary=True
        return row

    def state_dict(self):
        if not self._boundary:raise RuntimeError('Only complete rollout/update checkpoints are supported')
        import mujoco
        spec=mujoco.mjtState.mjSTATE_INTEGRATION;environments=[]
        for env in self.envs:
            base=env.unwrapped;state=np.empty(mujoco.mj_stateSize(base.model,spec))
            mujoco.mj_getState(base.model,base.data,state,spec)
            wrapper=env
            while '_elapsed_steps' not in vars(wrapper):wrapper=wrapper.env
            environments.append(dict(integration=torch.from_numpy(state),elapsed_steps=wrapper._elapsed_steps,
                rng=json.dumps(base.np_random.bit_generator.state,sort_keys=True)))
            if self.config['environment']=='MO-Ant-v2':
                # Ant's reward starts from the post-step cached body position.
                # mj_forward at reload recomputes it at the integrated qpos.
                environments[-1]['torso_xpos']=torch.from_numpy(base.get_body_com('torso').copy())
            if self.config['environment']=='MO-Humanoid-v2':
                # The next reward reads the post-step center-of-mass cache.
                # Integration state alone cannot reproduce this value after
                # mj_forward recomputes positions at the integrated qpos.
                environments[-1]['body_xipos']=torch.from_numpy(base.data.xipos.copy())
        return _cpu(dict(schema=CHECKPOINT_SCHEMA,config=self.config,contract=self.contract,
            model_spec=self.model_spec,runtime=self.runtime,device_type=self.device.type,
            model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),sampler_rng=self.generator.get_state(),
            environments=environments,observations=torch.from_numpy(self.observations.copy()),
            partial_returns=torch.from_numpy(self.partial_returns.copy()),updates=self.updates,
            transitions=self.transitions,optimizer_steps=self.optimizer_steps,episodes=self.episodes,history=self.history))

    def save(self,path):return _save(path,self.state_dict())

    @classmethod
    def load(cls,path,*,device='cpu'):
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state.get('schema')!=CHECKPOINT_SCHEMA:raise ValueError('Not a preference PPO training checkpoint')
        obj=cls(**state['config'],device=device)
        try:
            if state['contract']!=obj.contract or state['model_spec']!=obj.model_spec or state['runtime']!=obj.runtime or state['device_type']!=obj.device.type:
                raise ValueError('Recovery requires matching source, XML, dimensions, dependencies and backend')
            obj.model.load_state_dict(state['model']);obj.optimizer.load_state_dict(state['optimizer'])
            obj.generator.set_state(state['sampler_rng'])
            import mujoco
            spec=mujoco.mjtState.mjSTATE_INTEGRATION
            if len(obj.envs)!=len(state['environments']):raise ValueError('Saved environment count changed')
            for env,saved in zip(obj.envs,state['environments']):
                base=env.unwrapped;array=saved['integration'].numpy()
                mujoco.mj_setState(base.model,base.data,array,spec);mujoco.mj_forward(base.model,base.data)
                mujoco.mj_setState(base.model,base.data,array,spec)
                base.np_random.bit_generator.state=json.loads(saved['rng'])
                if state['config']['environment']=='MO-Ant-v2':
                    cache=saved.get('torso_xpos')
                    if cache is None or cache.shape!=(3,) or not torch.isfinite(cache).all():
                        raise ValueError('Ant recovery requires the saved reward body-position cache')
                    base.data.body('torso').xpos[:]=cache.numpy()
                if state['config']['environment']=='MO-Humanoid-v2':
                    cache=saved.get('body_xipos')
                    if cache is None or tuple(cache.shape)!=base.data.xipos.shape or not torch.isfinite(cache).all():
                        raise ValueError('Humanoid recovery requires the saved center-of-mass position cache')
                    base.data.xipos[:]=cache.numpy()
                wrapper=env
                while '_elapsed_steps' not in vars(wrapper):wrapper=wrapper.env
                wrapper._elapsed_steps=saved['elapsed_steps']
            obj.observations=state['observations'].numpy().copy();obj.partial_returns=state['partial_returns'].numpy().copy()
            for key in ('updates','transitions','optimizer_steps','episodes','history'):setattr(obj,key,copy.deepcopy(state[key]))
            return obj
        except Exception:obj.close();raise

    def export_policy(self,path):
        if not self._boundary:raise RuntimeError('Policy export requires a complete update')
        with torch.inference_mode():
            observations=self._tensor(self.observations)
            probes=dict(observations=observations,latent_mean=self.model.actor(observations),
                physical_mean_action=self.model.action(self.model.actor(observations)),values=self.model.critic(observations))
        return _save(path,dict(schema=POLICY_SCHEMA,config=self.config,contract=self.contract,
            model_spec=self.model_spec,runtime=self.runtime,model=self.model.state_dict(),
            transitions=self.transitions,updates=self.updates,inference_probes=probes))

    def close(self):
        for env in self.envs:env.close()


def load_policy(path,*,device='cpu',atol=2e-6,rtol=2e-5):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state.get('schema')!=POLICY_SCHEMA:raise ValueError('Not a preference PPO policy bundle')
    contract=environment_contract(state['config']['environment']);runtime=_runtime(contract)
    if contract!=state['contract']:raise ValueError('Policy environment contract changed')
    for key in ('gymnasium','mujoco','numpy'):
        if runtime['versions'][key]!=state['runtime']['versions'][key]:raise ValueError('Simulator version changed')
    if runtime['xml_sha256']!=state['runtime']['xml_sha256'] or runtime['implementation']!=state['runtime']['implementation']:
        raise ValueError('Policy implementation/XML changed')
    with torch.random.fork_rng(devices=[]):model=PGMorlActorCritic(**state['model_spec']).to(device)
    model.load_state_dict(state['model']);model.eval();p=state['inference_probes']
    with torch.inference_mode():
        obs=p['observations'].to(device)
        actual={'latent_mean':model.actor(obs),'physical_mean_action':model.action(model.actor(obs)),'values':model.critic(obs)}
    errors={}
    for key,value in actual.items():
        torch.testing.assert_close(value.cpu(),p[key],atol=atol,rtol=rtol)
        errors[key]=float((value.cpu()-p[key]).abs().max())
    return model,state,dict(status='passed_inference_probes',max_absolute_errors=errors,atol=atol,rtol=rtol)


def evaluate_policy(path,*,episodes=20,reset_seed=300000,action_seed=310000,mode='stochastic',device='cpu'):
    """Raw episodic returns with explicit policy and environment reset seeds.

    Humanoid has source-defined stochastic resets; the other tasks reset to a
    fixed initial state. Mean actions remove only policy sampling randomness.
    """
    if type(episodes) is not int or episodes<1 or mode not in ('stochastic','mean'):raise ValueError('Invalid evaluation configuration')
    if any(type(v) is not int or not 0<=v<2**32-episodes for v in (reset_seed,action_seed)):raise ValueError('uint32 seeds required')
    model,state,reload=load_policy(path,device=device);env=make_pgmorl(state['config']['environment'])
    returns=[];steps=[];action_hashes=[]
    try:
        with torch.inference_mode():
            for i in range(episodes):
                observation,_=env.reset(seed=reset_seed+i);rng=torch.Generator(device='cpu').manual_seed(action_seed+i)
                total=np.zeros(len(state['contract']['objectives']));hasher=hashlib.sha256()
                for step in range(state['contract']['max_episode_steps']):
                    obs=torch.as_tensor(observation,dtype=torch.float32,device=device)
                    distribution=model.distribution(obs)
                    latent=distribution.mean
                    if mode=='stochastic':latent=latent+distribution.scale*torch.randn(latent.shape,generator=rng).to(device)
                    action=model.action(latent).cpu().numpy();hasher.update(action.tobytes())
                    observation,reward,terminated,truncated,_=env.step(action)
                    if not np.isfinite(reward).all() or not np.isfinite(observation).all():raise FloatingPointError('Nonfinite policy evaluation')
                    total+=reward
                    if terminated or truncated:break
                returns.append(total.tolist());steps.append(step+1);action_hashes.append(hasher.hexdigest())
    finally:env.close()
    vectors=np.asarray(returns)
    return dict(environment=state['contract']['identity'],preference=state['config']['preference'],
        training_seed=state['config']['seed'],policy_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        episodes=episodes,reset_seed_list=list(range(reset_seed,reset_seed+episodes)),
        action_seed_list=list(range(action_seed,action_seed+episodes)) if mode=='stochastic' else None,
        reset_is_deterministic=state['contract']['reset']=='deterministic_initial_state',
        reset_distribution=state['contract']['reset'],mode=mode,episode_vector_returns=returns,episode_steps=steps,
        action_trajectory_sha256=action_hashes,transitions=sum(steps),mean_vector_return=vectors.mean(0).tolist(),
        episode_sample_sd=vectors.std(0,ddof=1).tolist() if episodes>1 else None,
        training_transitions=state['transitions'],training_updates=0,evaluation_discount=None,
        inference_reload=reload,device=str(device))
