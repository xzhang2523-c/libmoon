"""Exercise installed PSL, modern MOBO and optional MORL outside the checkout.

Run with an installed wheel, for example:
python -I /path/to/scripts/validate_method_installation.py --output /new/path --with-morl
The finite analytic queries and short simulator checks are software validation.
No archived experiment, data set or training checkpoint is used.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

import numpy as np
import torch


def same(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(v, right[k]) for k, v in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right


def psl(problem, output, method, child=False):
    from libmoon.solver.psl.hv1_workflow import HV1PSLWorkflow
    from libmoon.solver.psl.hv2_workflow import HV2PSLWorkflow
    config = dict(identity='installed-' + method + '-fixture', seed=17, batch_size=4)
    workflow = (HV1PSLWorkflow(problem, reference=[3., 3.], **config) if method == 'hv1'
                else HV2PSLWorkflow(problem, ideal=[0., 0.], **config))
    if child:
        workflow.load(output / (method + '-prefix.pt'))
        workflow.step()
        expected = torch.load(output / (method + '-expected.pt'), weights_only=True)
        assert same(workflow.state_dict(), expected), method + ' fresh-process continuation differs'
        return
    workflow.step()
    workflow.save(output / (method + '-prefix.pt'))
    workflow.step()
    torch.save(workflow.state_dict(), output / (method + '-expected.pt'))
    x, y = workflow.predict([[.4, .8], [.8, .4]])
    assert x.shape == (2, problem.n_var) and y.shape == (2, 2)
    assert np.isfinite(x).all() and np.isfinite(y).all()


def value_only(output):
    from libmoon.solver.value_only_ea import run_value_only, resume_value_only, observed_front
    result = {}
    for method in ('nsga2', 'moead', 'sobol'):
        calls = []
        def objective(x):
            calls.extend(np.asarray(x).tolist())
            return np.column_stack(((x ** 2).sum(axis=1), ((x - .7) ** 2).sum(axis=1)))
        contract = dict(identity='installed-value-only-fixture', bounds=[[0.] * 4, [1.] * 4],
                        n_obj=2, reference=[5., 5.], method=method, seed=2,
                        budget=31, population_size=15)
        prefix = output / (method + '-prefix')
        run_value_only(objective, **contract, output=prefix, stop_after=17)
        assert len(calls) == 17
        def forbidden(_):
            raise AssertionError('Reload must not replay committed queries')
        resume_value_only(forbidden, prefix / 'checkpoint.json', identity=contract['identity'],
                          output=output / (method + '-reload'), stop_after=17)
        resumed = output / (method + '-resumed')
        summary = resume_value_only(objective, prefix / 'checkpoint.json',
                                   identity=contract['identity'], output=resumed)
        assert len(calls) == summary['attempted'] == summary['completed'] == 31
        whole = output / (method + '-whole')
        run_value_only(objective, **contract, output=whole)
        a = json.loads((resumed / 'checkpoint.json').read_text())['state']
        b = json.loads((whole / 'checkpoint.json').read_text())['state']
        keys = ('config', 'x', 'y', 'batches', 'pending_unit_x', 'pending_raw_y', 'backend_witness')
        assert all(a[k] == b[k] for k in keys), method + ' value-only recovery differs'
        front = observed_front(resumed / 'checkpoint.json')
        assert front['queries'] == 31 and front['hypervolume'] >= 0
        result[method] = dict(queries_per_path=31, fixture_queries_all_paths=len(calls),
                              zero_query_reload=True, exact_recovery=True)
    return result


def gpils(output, child=False):
    from libmoon.solver.morl.gpils_workflow import GPILSPredictor, GPILSTraining
    checkpoint = output / 'gpils-prefix.pt'
    if child:
        trainer = GPILSTraining.load(checkpoint, device='cpu')
        try:
            before = trainer.ledger.snapshot()
            trainer.run_iteration()
            expected = torch.load(output / 'gpils-expected.pt', weights_only=True)
            assert same(trainer.state_dict(), expected), 'GPI-LS fresh-process continuation differs'
            delta = {k: v - before[k] for k, v in trainer.ledger.snapshot().items()}
            (output / 'gpils-recovery-control.json').write_text(json.dumps(delta), encoding='utf-8')
        finally:
            trainer.close()
        return
    trainer = GPILSTraining('MO-Hopper-v3', 0, device='cpu', timesteps_per_iteration=16,
                           selection_episodes=1, net_arch=(16, 16), buffer_size=64,
                           batch_size=4, learning_starts=4, gradient_updates=1, per=False)
    predictor = None
    try:
        initial = {k: v.clone() for k, v in trainer.agent.policy.state_dict().items()}
        trainer.run_iteration()
        assert trainer.ledger.training == 16 and trainer.agent._n_updates > 0
        assert any(not torch.equal(initial[k], v) for k, v in trainer.agent.policy.state_dict().items())
        trainer.save(checkpoint)
        trainer.run_iteration()
        assert trainer.ledger.training == 32
        torch.save(trainer.state_dict(), output / 'gpils-expected.pt')
        evaluated = trainer.evaluate([[1 / 3] * 3], episodes=1)
        assert evaluated['final_evaluation_interactions'] == evaluated['preferences'][0]['episodes'][0]['length']
        predictor = GPILSPredictor(checkpoint, device='cpu')
        observation, _ = predictor.env.reset(seed=123)
        assert np.isfinite(predictor.action(observation, [1 / 3] * 3, use_gpi=True)).all()
        return dict(primary=trainer.ledger.snapshot(), native_update_count=trainer.agent._n_updates,
                    real_parameter_update=True, CPU_predictor=True, ordinary_replay=True)
    finally:
        trainer.close()
        if predictor is not None:
            predictor.close()


def mobo(output):
    from libmoon.solver.mobo.unified_workflow import run_mobo, resume_mobo
    design = np.array([[.1, .2], [.3, .7], [.6, .4], [.9, .8]])
    def objective(x):
        return np.column_stack(((x ** 2).sum(axis=1), ((x - 1) ** 2).sum(axis=1)))
    contract = dict(identity='installed-quadratic-fixture', bounds=[[0., 0.], [1., 1.]],
                    n_obj=2, reference=[3., 3.])
    result = {}
    for method in ('qlogehvi', 'qlognparego'):
        calls = []
        def counted(x):
            calls.extend(np.asarray(x).tolist())
            return objective(x)
        options = dict(mc_samples=8, num_restarts=1, raw_samples=8, maxiter=4)
        start = time.perf_counter()
        prefix = output / (method + '-prefix')
        run_mobo(counted, **contract, method=method, output=prefix,
                 initial_design=design, initial_observations=objective(design),
                 initial_source='declared-fixed-analytic-values', seed=19,
                 budget=8, batch=2, stop_after=6, solver_options=options)
        assert len(calls) == 2
        resumed = output / (method + '-resumed')
        report = resume_mobo(counted, prefix / 'checkpoint.json', **contract, output=resumed)
        assert len(calls) == 4 and report['charged'] == 8 and report['reused_initial'] == 4
        assert report['new_attempted'] == 4 and report['failed'] == 0
        whole = output / (method + '-whole')
        run_mobo(objective, **contract, method=method, output=whole,
                 initial_design=design, initial_observations=objective(design),
                 initial_source='declared-fixed-analytic-values', seed=19,
                 budget=8, batch=2, solver_options=options)
        a = json.loads((resumed / 'checkpoint.json').read_text())['state']
        b = json.loads((whole / 'checkpoint.json').read_text())['state']
        keys = ['config', 'x', 'y', 'rng', 'hv']
        if method == 'qlognparego':
            keys.append('acquisition_batches')
        assert all(a[k] == b[k] for k in keys), f'{method} recovery differs'
        result[method] = dict(charged_per_path=8, reused_initial_per_path=4,
                              new_fixture_queries_all_paths=8, exact_recovery=True,
                              seconds=time.perf_counter() - start)
    return result


def morl(output, child=False):
    from libmoon.solver.morl.capql_baselines import CAPQLTraining
    if child:
        trainer = CAPQLTraining.load(output / 'capql-prefix.pt', device='cpu')
        try:
            trainer.step()
            expected = torch.load(output / 'capql-expected.pt', weights_only=True)
            assert same(trainer.state_dict(), expected), 'CAPQL fresh-process continuation differs'
        finally:
            trainer.close()
        return
    modules = ('capql_cli', 'morld_workflow', 'pgmorl_baselines_workflow')
    for name in modules:
        subprocess.run([sys.executable, '-I', '-m', 'libmoon.solver.morl.' + name, '--help'],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True)
    population_checks = {}
    for module, key in (('morld_workflow', 'morld'), ('pgmorl_baselines_workflow', 'pgmorl')):
        runner_type = importlib.import_module('libmoon.solver.morl.' + module).Runner
        runner = runner_type('MO-HalfCheetah-v2', 19, 'cpu', output / key)
        try:
            runner.save()
            checkpoint = output / key / 'checkpoint-latest.pt'
            expected = torch.load(checkpoint, weights_only=True)
            network = (runner.algo.population[0].wrapped.actor if key == 'morld'
                       else runner.algo.agents[0].networks)
            weight = next(network.parameters())
            with torch.no_grad():
                weight.add_(.25)
            runner.load()
            runner.save()
            assert same(torch.load(checkpoint, weights_only=True), expected), key + ' initial reload differs'
            network = (runner.algo.population[0].wrapped.actor if key == 'morld'
                       else runner.algo.agents[0].networks)
            dim = (runner.env.observation_space.shape[0] if key == 'morld'
                   else runner.algo.env.single_observation_space.shape[0])
            with torch.no_grad():
                obs = torch.zeros((1, dim))
                action = network.get_action(obs)[2] if key == 'morld' else network.actor_mean(obs)
            assert torch.isfinite(action).all() and action.shape == (1, 6)
            population_checks[key] = dict(initial_state_reload_exact=True, policy_forward=True,
                                          new_training_updates=0)
        finally:
            (runner.env if key == 'morld' else runner.algo.env).close()
            runner.selection_env.close()
    trainer = CAPQLTraining('MO-HalfCheetah-v2', 19, device='cpu')
    try:
        for _ in range(trainer.agent.learning_starts + 1):
            trainer.step()
        assert trainer.optimizer_updates > 0
        trainer.save(output / 'capql-prefix.pt')
        trainer.step()
        torch.save(trainer.state_dict(), output / 'capql-expected.pt')
        transitions = trainer.interactions
    finally:
        trainer.close()
    return dict(cli_modules=list(modules), primary_transitions=transitions,
                fresh_process_replay_transitions=1, population_interfaces=population_checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--with-morl', action='store_true')
    parser.add_argument('--with-gpils', action='store_true')
    parser.add_argument('--with-value-only', action='store_true')
    parser.add_argument('--child', choices=['hv1', 'hv2', 'morl', 'gpils'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from libmoon.util import get_problem
    problem = get_problem('VLMOP2', n_var=3)
    if args.child:
        if args.child in ('hv1', 'hv2'):
            psl(problem, args.output, args.child, True)
        elif args.child == 'gpils':
            gpils(args.output, True)
        else:
            morl(args.output, True)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    import libmoon
    origin = Path(libmoon.__file__).resolve()
    repo = Path(__file__).resolve().parents[1]
    if origin.is_relative_to(repo / 'libmoon') or not origin.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f'Expected an installed wheel in this environment, got {origin}')
    if Path.cwd().resolve().is_relative_to(repo):
        raise RuntimeError('Run this user qualification from a directory outside the checkout')
    for name in ('psl.hv1_workflow', 'psl.hv2_workflow', 'mobo.qlogehvi_workflow', 'mobo.qlognparego_workflow'):
        importlib.import_module('libmoon.solver.' + name)
    subprocess.run([sys.executable, '-I', '-m', 'pip', 'check'], check=True)
    def child(name):
        subprocess.run([sys.executable, '-I', str(Path(__file__).resolve()), '--output',
                        str(args.output), '--child', name], check=True, env=os.environ.copy())
    psl_checks = {}
    for method in ('hv1', 'hv2'):
        psl(problem, args.output, method)
        child(method)
        psl_checks[method] = dict(primary_updates=2, recovery_replay_updates=1,
                                  exact_fresh_process_recovery=True)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        result = dict(origin=str(origin), python=sys.version, torch=str(torch.__version__),
                      psl=psl_checks, mobo=mobo(args.output))
    result['warnings'] = [str(w.message) for w in captured]
    if args.with_morl:
        result['morl'] = morl(args.output)
        child('morl')
        result['morl']['exact_fresh_process_capql_recovery'] = True
    if args.with_gpils:
        result['gpils'] = gpils(args.output)
        child('gpils')
        result['gpils']['recovery_control'] = json.loads((args.output / 'gpils-recovery-control.json').read_text())
        result['gpils']['exact_fresh_process_recovery'] = True
    if args.with_value_only:
        result['value_only'] = value_only(args.output)
    result.update(status='passed', formal_training=False, cuda_updates=0,
                  official_test_used=False, wall_time_limit=None)
    (args.output / 'RESULT.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
