"""Public runner budget admission and real finite backend training contracts."""
import importlib
import copy
import json
import sys

import numpy as np
import torch

import pytest

pytest.importorskip('mujoco')
pytest.importorskip('morl_baselines')
pytest.importorskip('mo_gymnasium')


@pytest.mark.parametrize('name',['morld_workflow','pgmorl_baselines_workflow','capql_cli'])
@pytest.mark.parametrize('budget',[0,-1])
def test_invalid_cli_budget_rejected_before_constructing_a_training_run(tmp_path,monkeypatch,name,budget):
    module=importlib.import_module('libmoon.solver.morl.'+name)
    constructed=[]
    def forbid(*args,**kwargs):
        constructed.append(args)
        raise AssertionError('Invalid budget reached environment/learner construction')
    monkeypatch.setattr(module,'CAPQLTraining' if name=='capql_cli' else 'Runner',forbid)
    output=tmp_path/'new-run'
    monkeypatch.setattr(sys,'argv',['morl','--environment','MO-HalfCheetah-v2',
        '--budget',str(budget),'--output',str(output)])
    with pytest.raises(SystemExit) as error:module.main()
    assert error.value.code==2 and not constructed and not output.exists()


def exact(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a) is type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return type(a) is type(b) and a==b


@pytest.fixture
def short_envs(monkeypatch):
    from libmoon.solver.morl import morl_baselines_adapter as adapter
    from libmoon.solver.morl import pgmorl_baselines_workflow as pg
    original=adapter.make_pgmorl
    def make(task):
        env=original(task)
        env._max_episode_steps=2
        return env
    monkeypatch.setattr(adapter,'make_pgmorl',make)
    monkeypatch.setattr(pg,'make_pgmorl',make)


def close_runner(runner,pg=False):
    (runner.algo.env if pg else runner.env).close()
    runner.selection_env.close()


def test_morld_full_loop_and_interrupted_native_exchange_recovery(tmp_path,short_envs):
    from libmoon.solver.morl.morld_workflow import Runner
    def create(output):
        runner=Runner('MO-HalfCheetah-v2',5,'cpu',output)
        runner.algo.exchange_every=4
        for policy in runner.algo.population:
            policy.wrapped.learning_starts=1
            policy.wrapped.batch_size=2
        return runner
    reference=create(tmp_path/'reference')
    try:
        reference.train(8,False)
        assert reference.ledger.training==8 and reference.updates>0
        assert reference.ledger.selection>0 and reference.ledger.final_evaluation>0
        reference.save()
        expected=torch.load(reference.output/'checkpoint-latest.pt',weights_only=True)
    finally:close_runner(reference)
    prefix=create(tmp_path/'continued')
    save=prefix.save
    def stop_at_exchange():
        save()
        if prefix.ledger.training==4:raise KeyboardInterrupt('finite fixture at native exchange boundary')
    prefix.save=stop_at_exchange
    try:
        with pytest.raises(KeyboardInterrupt,match='native exchange'):prefix.train(8,False)
        state=torch.load(prefix.output/'checkpoint-latest.pt',weights_only=True)
        assert state['training']==state['ledger']['training_interactions']==4
    finally:close_runner(prefix)
    restored=create(tmp_path/'continued')
    try:
        restored.train(8,True)
        restored.save()
        actual=torch.load(restored.output/'checkpoint-latest.pt',weights_only=True)
        assert exact(expected,actual),'Native-exchange continuation differs from uninterrupted training'
        result=json.loads((restored.output/'evaluation.json').read_text())
        assert result['training_interactions']==8 and result['total_interactions']==sum(
            result[k] for k in ['training_interactions','selection_interactions','final_evaluation_interactions'])
    finally:close_runner(restored)


def test_pgmorl_warmup_evolution_and_iteration_boundary_recovery(tmp_path,short_envs):
    from libmoon.solver.morl.pgmorl_baselines_workflow import Runner
    # Native prediction needs four distinct neighbors; two agents only test construction.
    options=dict(num_envs=1,pop_size=4,warmup_iterations=1,steps_per_iteration=64,evolutionary_iterations=1)
    def create(output):return Runner('MO-HalfCheetah-v2',5,'cpu',output,algorithm_options=options)
    reference=create(tmp_path/'reference')
    try:
        reference.train(512,False)
        assert reference.iteration==2 and reference.stage=='evolution' and reference.remaining_generation==0
        # NEXT_STEP autoreset slots reset the vector environment without env.step.
        # Every 64-slot rollout has 43 actual transitions for this two-step horizon.
        assert reference.algo.global_step==512
        assert reference.ledger.training==8*(64-64//3) and reference.updates>0
        assert reference.ledger.selection>0 and reference.ledger.final_evaluation>0
        assert len(reference.algo.archive.individuals)>0
        reference.save()
        expected=torch.load(reference.output/'checkpoint-latest.pt',weights_only=True)
    finally:close_runner(reference,True)
    prefix=create(tmp_path/'continued')
    save=prefix.save
    def stop_at_iteration():
        save()
        if prefix.iteration==1:raise KeyboardInterrupt('finite fixture at native PPO iteration')
    prefix.save=stop_at_iteration
    try:
        with pytest.raises(KeyboardInterrupt,match='native PPO iteration'):prefix.train(512,False)
        saved=torch.load(prefix.output/'checkpoint-latest.pt',weights_only=True)
        assert saved['iteration']==1 and saved['global_step']==256
        assert saved['ledger']['training_interactions']==4*(64-64//3)
    finally:close_runner(prefix,True)
    restored=create(tmp_path/'continued')
    try:
        restored.train(512,True)
        restored.save()
        actual=torch.load(restored.output/'checkpoint-latest.pt',weights_only=True)
        assert exact(expected,actual),'Native PPO-iteration continuation differs from uninterrupted training'
        checkpoint=restored.output/'checkpoint-latest.pt'
        weights=copy.deepcopy(restored.algo.agents[0].networks.state_dict())
        for field,value,message in [('task','MO-Hopper-v3','task or backend'),
                                    ('algorithm_options',dict(options,pop_size=5),'schedule differs')]:
            invalid=copy.deepcopy(actual);invalid[field]=value;torch.save(invalid,checkpoint)
            with pytest.raises(ValueError,match=message):restored.load(for_training=True)
            assert exact(weights,restored.algo.agents[0].networks.state_dict())
        torch.save(actual,checkpoint)
    finally:close_runner(restored,True)


@pytest.mark.parametrize('options',[[],{'pop_size':0},{'num_envs':True},{'learning_rate':.01}])
def test_pgmorl_bad_schedule_rejects_before_creating_output(tmp_path,options):
    from libmoon.solver.morl.pgmorl_baselines_workflow import Runner
    output=tmp_path/'never-created'
    with pytest.raises(ValueError,match='supported positive integers'):
        Runner('MO-HalfCheetah-v2',5,'cpu',output,algorithm_options=options)
    assert not output.exists()


@pytest.mark.parametrize('name',['morld_workflow','pgmorl_baselines_workflow','capql_cli'])
@pytest.mark.parametrize('budget',[0,-1])
def test_direct_entry_rejects_bad_budget_before_accessing_training_state(name,budget):
    module=importlib.import_module('libmoon.solver.morl.'+name)
    with pytest.raises(ValueError,match='budget must be positive'):
        if name=='capql_cli':module.run(type('Args',(),{'budget':budget})())
        else:object.__new__(module.Runner).train(budget,False)


@pytest.mark.parametrize('name',['morld_workflow','pgmorl_baselines_workflow'])
def test_cli_failure_after_real_optimizer_update_records_and_closes(tmp_path,short_envs,monkeypatch,name):
    module=importlib.import_module('libmoon.solver.morl.'+name)
    runner_type=module.Runner
    closed=[];created=[]
    def create(task,seed,device,output):
        if name=='morld_workflow':
            runner=runner_type(task,seed,device,output)
            runner.algo.exchange_every=4
            for policy in runner.algo.population:
                policy.wrapped.learning_starts=1;policy.wrapped.batch_size=2
            training_env=runner.env
        else:
            runner=runner_type(task,seed,device,output,algorithm_options=dict(num_envs=1,pop_size=4,
                warmup_iterations=1,steps_per_iteration=64,evolutionary_iterations=1))
            training_env=runner.algo.env
        publish=runner.publish
        def after_update(state):
            publish(state)
            if state=='running' and runner.updates==1:
                raise ArithmeticError('fixture failure after one real native optimizer update')
        runner.publish=after_update
        for label,env in [('training',training_env),('selection',runner.selection_env)]:
            close=env.close
            def tracked(label=label,close=close):closed.append(label);close()
            monkeypatch.setattr(env,'close',tracked)
        created.append(runner)
        return runner
    monkeypatch.setattr(module,'Runner',create)
    output=tmp_path/'failed-entry'
    monkeypatch.setattr(sys,'argv',['morl','--environment','MO-HalfCheetah-v2','--seed','5',
        '--device','cpu','--budget','512' if name=='pgmorl_baselines_workflow' else '8','--output',str(output)])
    with pytest.raises(ArithmeticError,match='one real native optimizer'):module.main()
    status=json.loads((output/'status.json').read_text())
    assert status['state']=='failed' and created[0].updates==1 and status['training_interactions']>0
    assert closed==['training','selection']
    assert 'one real native optimizer update' in (output/'failure.txt').read_text()
