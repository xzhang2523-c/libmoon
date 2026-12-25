"""Real CPU backend state and CLI lifecycle, without long policy training."""
import copy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip('mujoco')
pytest.importorskip('morl_baselines')
pytest.importorskip('mo_gymnasium')
from libmoon.solver.morl.morld_workflow import Runner
from libmoon.solver.morl import capql_cli
from libmoon.solver.morl.capql_baselines import CAPQLTraining


def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a) is type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return type(a) is type(b) and a==b


def test_morld_real_update_archive_replay_and_task_mismatch(tmp_path):
    runner=Runner('MO-HalfCheetah-v2',5,'cpu',tmp_path)
    try:
        policy=runner.algo.population[0]
        agent=policy.wrapped
        agent.learning_starts=1
        agent.batch_size=2
        before={k:v.clone() for k,v in agent.actor.state_dict().items()}
        agent.train(3,eval_env=runner.selection_env)
        assert runner.updates>0 and not same(before,agent.actor.state_dict())
        assert runner.ledger.training==3
        runner.algo.global_step=3
        for member in runner.algo.population:member.wrapped.global_step=3
        runner.algo.archive.add(policy,np.array([1.,2.]))
        runner.save()
        path=tmp_path/'checkpoint-latest.pt'
        expected=torch.load(path,weights_only=True)
        assert expected['replay']['size']==3 and len(expected['archive'])==1
        for member in runner.algo.population:
            with torch.no_grad():next(member.wrapped.actor.parameters()).add_(.25)
        runner.algo.archive.individuals.clear();runner.algo.archive.evaluations.clear()
        runner.selection_env.reset()
        runner.load();runner.save()
        assert same(expected,torch.load(path,weights_only=True))
        bad=copy.deepcopy(expected);bad['task']='MO-Hopper-v3';torch.save(bad,path)
        with pytest.raises(ValueError,match='task or backend'):runner.load()
        bad=copy.deepcopy(expected);bad['replay']['max_size']+=1;torch.save(bad,path)
        with pytest.raises(ValueError,match='capacity'):runner.load()
    finally:
        runner.env.close();runner.selection_env.close()


def test_capql_cli_real_transitions_evaluation_and_resume(tmp_path,monkeypatch):
    # Keep the real evaluator, with one preference and a two-step episode horizon.
    from libmoon.solver.morl import capql_baselines
    original_make=capql_baselines.make_pgmorl
    def short_env(task):
        env=original_make(task);env._max_episode_steps=2
        return env
    monkeypatch.setattr(capql_baselines,'make_pgmorl',short_env)
    monkeypatch.setitem(capql_baselines.PREFERENCES,'MO-HalfCheetah-v2',[[.5,.5]])
    closed=[];original_close=CAPQLTraining.close
    def track_close(self):closed.append(self.interactions);return original_close(self)
    monkeypatch.setattr(CAPQLTraining,'close',track_close)
    args=SimpleNamespace(environment='MO-HalfCheetah-v2',seed=7,device='cpu',
        output=str(tmp_path/'run'),budget=4,resume=False)
    capql_cli.run(args)
    output=tmp_path/'run'
    status=json.loads((output/'status.json').read_text())
    evaluation=json.loads((output/'evaluation.json').read_text())
    assert status['state']=='completed' and status['training_interactions']==4
    assert evaluation['final_evaluation_interactions']==42
    assert evaluation['total_interactions']==46
    assert len(evaluation['preferences'][0]['episodes'])==21
    assert evaluation['preferences'][0]['episodes'][-1]['deterministic']
    policy=torch.load(output/'policy.pt',weights_only=True)
    checkpoint=torch.load(output/'checkpoint-latest.pt',weights_only=True)
    assert same(policy['policy'],checkpoint['policy'])
    with pytest.raises(FileExistsError,match='already contains'):capql_cli.run(args)
    args.resume=True;args.budget=6;capql_cli.run(args)
    assert json.loads((output/'status.json').read_text())['training_interactions']==6
    args.seed=8
    with pytest.raises(ValueError,match='task or seed'):capql_cli.run(args)
    assert closed==[4,6,6]


def test_capql_cli_records_real_transition_failure_and_closes(tmp_path,monkeypatch):
    original=CAPQLTraining.step
    created=[]
    close=CAPQLTraining.close
    def fail_after_prefix(self):
        if self.interactions==2:raise ArithmeticError('recorded transition failure')
        return original(self)
    def track_close(self):created.append(self);return close(self)
    monkeypatch.setattr(CAPQLTraining,'step',fail_after_prefix)
    monkeypatch.setattr(CAPQLTraining,'close',track_close)
    args=SimpleNamespace(environment='MO-HalfCheetah-v2',seed=3,device='cpu',
        output=str(tmp_path),budget=4,resume=False)
    with pytest.raises(ArithmeticError,match='recorded transition failure'):capql_cli.run(args)
    status=json.loads((tmp_path/'status.json').read_text())
    assert status['state']=='failed' and status['interactions']==2 and len(created)==1
    assert 'recorded transition failure' in (tmp_path/'failure.txt').read_text()
