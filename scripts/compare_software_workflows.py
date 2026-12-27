"""Finite matched-work comparison; direct references use actual upstream code.

All outputs are new. Run from an outside-repository working directory using the
already-qualified installed wheel. This file is evidence tooling, not a solver.
"""
from pathlib import Path
import argparse
import ast
import copy
import importlib.metadata as metadata
import json
import os
import random
import resource
import subprocess
import sys
import time
import traceback
import warnings
from types import SimpleNamespace

IMPORT_STARTED = time.perf_counter()
import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
AUTHOR = None
WORK = None


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng():
    return dict(torch=torch.get_rng_state().clone(), numpy=np.random.get_state(), python=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def original_node(relative, name, namespace):
    """Compile the unedited named node; never execute the script's CLI/imports."""
    path = AUTHOR / relative
    tree = ast.parse(path.read_text())
    node = next(x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def task():
    if __package__:
        from scripts.mobo_comparison.problems import comparison_problem
    else:
        from mobo_comparison.problems import comparison_problem
    return comparison_problem("RE21", n_var=4)


def direction_stream(random_state, batch=32):
    theta = random_state.uniform(0, np.pi / 2, (batch, 1))
    return torch.tensor(np.clip(np.column_stack((np.sin(theta[:, 0]), np.cos(theta[:, 0]))), .01, .99), dtype=torch.float32)


class AuthorPSL:
    """Author loss with explicitly matched caller-owned outer configuration."""
    def __init__(self, rule, seed):
        self.problem = task()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            widths = [2, 256, 256, 256, 256, 4]
            layers = []
            for i in range(len(widths) - 1):
                layers.extend([torch.nn.Linear(widths[i], widths[i+1]),
                               torch.nn.Sigmoid() if i == len(widths)-2 else torch.nn.ReLU()])
            self.model = torch.nn.Module()
            self.model.psl_model = torch.nn.Sequential(*layers)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=.001)
        self.random = np.random.RandomState(seed)
        self.rule, self.completed, self.losses = rule, 0, []
        self.loss = original_node('psl_main.py', 'psl_loss', dict(torch=torch))

    def forward(self, directions):
        p = self.problem
        return self.model.psl_model(directions) * torch.tensor(p.ubound-p.lbound, dtype=torch.float32) + torch.tensor(p.lbound, dtype=torch.float32)

    def step(self):
        directions = direction_stream(self.random)
        objectives = self.problem.evaluate(self.forward(directions))
        loss = self.loss(objectives, directions,
            SimpleNamespace(n_obj=2, decompose=self.rule, ideal_point=torch.zeros(2)),
            nadir_ref=torch.tensor([1.4, 1.4]))
        self.optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1, error_if_nonfinite=True)
        self.optimizer.step()
        self.completed += 1
        self.losses.append(float(loss.detach()))
        return dict(loss=float(loss.detach()), gradient_norm=float(norm))

    def state_dict(self):
        return copy.deepcopy(dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
            sampling_rng=self.random.get_state(), completed=self.completed, losses=self.losses))

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        s = torch.load(path, weights_only=False)
        self.model.load_state_dict(s['model'])
        self.optimizer.load_state_dict(s['optimizer'])
        self.random.set_state(s['sampling_rng'])
        self.completed, self.losses = s['completed'], s['losses']


def psl(group, side, seed, output, child=False):
    from libmoon.solver.psl.hv1_workflow import HV1PSLWorkflow
    from libmoon.solver.psl.hv2_workflow import HV2PSLWorkflow
    tick = time.perf_counter()
    if side == 'libmoon':
        cls = HV1PSLWorkflow if group == 'hv1' else HV2PSLWorkflow
        extra = dict(reference=[1.4, 1.4]) if group == 'hv1' else dict(ideal=[0., 0.])
        obj = cls(task(), identity='G3-RE21-common-profile', seed=seed, batch_size=32, **extra)
    else:
        obj = AuthorPSL(group, seed)
    init_seconds = time.perf_counter()-tick
    if child:
        tick = time.perf_counter()
        obj.load(output / 'boundary.pt')
        load_seconds = time.perf_counter()-tick
        assert same(obj.state_dict(), torch.load(output / 'boundary-state.pt', weights_only=False))
        tick = time.perf_counter()
        for _ in range(16):
            obj.step()
        recovery_seconds = time.perf_counter()-tick
        assert same(obj.state_dict(), torch.load(output / 'expected.pt', weights_only=False))
        return dict(exact=True, load_seconds=load_seconds, replay_seconds=recovery_seconds,
                    control_updates=16, control_objective_vectors=512)
    torch.save(obj.model.state_dict(), output / 'initial.pt')
    update_seconds = save_seconds = 0.
    for update in range(32):
        tick = time.perf_counter()
        obj.step()
        update_seconds += time.perf_counter()-tick
        if update == 15:
            tick = time.perf_counter()
            obj.save(output / 'boundary.pt')
            save_seconds += time.perf_counter()-tick
            torch.save(obj.state_dict(), output / 'boundary-state.pt')
    tick = time.perf_counter()
    obj.save(output / 'final.pt')
    save_seconds += time.perf_counter()-tick
    torch.save(obj.state_dict(), output / 'expected.pt')
    directions = direction_stream(np.random.RandomState(99), 20)
    tick = time.perf_counter()
    if side == 'libmoon':
        decisions = obj.generate(directions)
    else:
        with torch.no_grad():
            decisions = obj.forward(directions).numpy()
    inference_seconds = time.perf_counter()-tick
    values = task().evaluate(decisions)
    torch.save(dict(model=obj.model.state_dict(), optimizer=obj.optimizer.state_dict(),
                    losses=obj.losses), output / 'numerical.pt')
    np.savez(output / 'predictions.npz', x=decisions, y=values)
    return dict(init_seconds=init_seconds, compute_seconds=update_seconds,
                save_seconds=save_seconds, inference_seconds=inference_seconds,
                checkpoint_bytes=(output/'final.pt').stat().st_size,
                updates=32, objective_vectors=1024, evaluation_vectors=20,
                parameters=sum(p.numel() for p in obj.model.parameters()))


def direct_acquisition(unit_x, y, reference, options):
    """Independent direct BoTorch program, no LibMOON backend helpers."""
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning
    from botorch.optim import optimize_acqf
    x = torch.tensor(unit_x, dtype=torch.float64)
    max_y, max_ref = -torch.tensor(y, dtype=torch.float64), -torch.tensor(reference, dtype=torch.float64)
    tick = time.perf_counter()
    model = SingleTaskGP(x, max_y, outcome_transform=Standardize(m=2))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    fitted = time.perf_counter()-tick
    tick = time.perf_counter()
    sampler_seed = int(torch.randint(0, 2**31-1, (1,)).item())
    acquisition = qLogExpectedHypervolumeImprovement(model=model, ref_point=max_ref.tolist(),
        partitioning=NondominatedPartitioning(ref_point=max_ref, Y=max_y),
        sampler=SobolQMCNormalSampler(sample_shape=torch.Size([options['mc_samples']]), seed=sampler_seed))
    candidate, _ = optimize_acqf(acquisition, bounds=torch.stack((torch.zeros(4, dtype=torch.float64),
        torch.ones(4, dtype=torch.float64))), q=2, num_restarts=options['num_restarts'],
        raw_samples=options['raw_samples'], options={'maxiter': options['maxiter']}, sequential=False)
    return candidate.detach().numpy(), fitted, time.perf_counter()-tick


def mobo(side, seed, output, child=False):
    from libmoon.solver.mobo.unified_workflow import run_mobo, resume_mobo
    # Load both sides' backend before the compute timer, with no fit or query.
    from libmoon.solver.mobo.qlogehvi_workflow import _load_backend
    _load_backend()
    p = task()
    design = torch.quasirandom.SobolEngine(4, scramble=True, seed=91).draw(8).double().numpy()
    physical = p.lbound + design * (p.ubound-p.lbound)
    saved_values = np.load(WORK / 'initial-re21.npz')['y']
    contract = dict(identity='G3-RE21-common-profile', bounds=[p.lbound.tolist(), p.ubound.tolist()],
                    n_obj=2, reference=[1.4, 1.4])
    options = dict(mc_samples=32, num_restarts=2, raw_samples=32, maxiter=40)
    calls = []
    def callback(x):
        calls.extend(np.asarray(x).tolist())
        return p.evaluate(np.asarray(x))
    tick = time.perf_counter()
    if side == 'libmoon':
        if child:
            result = resume_mobo(callback, output/'prefix/checkpoint.json', **contract, output=output/'recovery')
            current = json.loads((output/'recovery/checkpoint.json').read_text())['state']
            expected = json.loads((output/'whole/checkpoint.json').read_text())['state']
            assert all(current[k] == expected[k] for k in ('x', 'y', 'rng', 'hv', 'config'))
            return dict(exact=True, load_and_replay_seconds=time.perf_counter()-tick, control_queries=len(calls))
        run_mobo(callback, **contract, method='qlogehvi', seed=seed, budget=12, batch=2,
            initial_design=design, initial_observations=saved_values, initial_source='shared-G3-RE21-values',
            solver_options=options, output=output/'prefix', stop_after=10)
        prefix_seconds = time.perf_counter()-tick
        result = resume_mobo(callback, output/'prefix/checkpoint.json', **contract, output=output/'whole')
        elapsed = time.perf_counter()-tick
        state = json.loads((output/'whole/checkpoint.json').read_text())['state']
        compute = result['timing']['fit_seconds']+result['timing']['acquisition_seconds']
        np.savez(output/'observations.npz', x=state['x'], y=state['y'])
        return dict(compute_seconds=compute, end_to_end_seconds=elapsed, prefix_seconds=prefix_seconds,
            fit_seconds=result['timing']['fit_seconds'], acquisition_seconds=result['timing']['acquisition_seconds'],
            checkpoint_bytes=(output/'whole/checkpoint.json').stat().st_size,
            journal_bytes=(output/'whole/queries.jsonl').stat().st_size,
            new_queries=len(calls), imported_observations=8, charged_budget=result['completed'])
    if child:
        state = torch.load(output/'boundary.pt', weights_only=False)
        x, y = state['x'], state['y']
        restore_rng(state['rng'])
    else:
        seed_all(seed)
        x, y = physical.copy(), saved_values.copy()
    fitted = acquired = serialization = 0.
    while len(x) < 12:
        unit, fit, acq = direct_acquisition((x-p.lbound)/(p.ubound-p.lbound), y, contract['reference'], options)
        fitted += fit
        acquired += acq
        next_x = p.lbound + unit * (p.ubound-p.lbound)
        x, y = np.concatenate((x, next_x)), np.concatenate((y, callback(next_x)))
        tick_save = time.perf_counter()
        state = dict(config=contract, solver_options=options, x=x, y=y, rng=rng())
        torch.save(state, output/('boundary.pt' if len(x)==10 else 'direct-final.pt' if not child else 'recovery.pt'))
        serialization += time.perf_counter()-tick_save
    elapsed = time.perf_counter()-tick
    if child:
        assert same(state, torch.load(output/'direct-final.pt', weights_only=False))
        return dict(exact=True, load_and_replay_seconds=elapsed, control_queries=len(calls))
    np.savez(output/'observations.npz', x=x, y=y)
    return dict(compute_seconds=fitted+acquired, end_to_end_seconds=elapsed,
                fit_seconds=fitted, acquisition_seconds=acquired, save_seconds=serialization,
                checkpoint_bytes=(output/'direct-final.pt').stat().st_size,
                new_queries=len(calls), imported_observations=8, charged_budget=12,
                manual_checkpoint_journal=False)


class NativeGPI:
    """A caller's complete native outer loop and explicit recovery state."""
    def __init__(self, seed):
        from libmoon.problem.morl.pgmorl import make_pgmorl
        from libmoon.solver.morl.morl_baselines_adapter import CountedEnv, InteractionLedger
        from morl_baselines.multi_policy.gpi_pd.gpi_pd_continuous_action import GPILSContinuousAction
        from morl_baselines.multi_policy.linear_support.linear_support import LinearSupport
        seed_all(seed)
        self.ledger = InteractionLedger()
        self.env = CountedEnv(make_pgmorl('MO-Hopper-v3'), self.ledger, 'training')
        self.selection_env = CountedEnv(make_pgmorl('MO-Hopper-v3'), self.ledger, 'selection')
        self.env.reset(seed=seed)
        self.env.action_space.seed(seed)
        self.selection_env.reset(seed=seed+10000)
        self.selection_env.action_space.seed(seed+10000)
        self.agent = GPILSContinuousAction(self.env, seed=seed, device='cpu', log=False,
            net_arch=[32, 32], buffer_size=512, batch_size=16, learning_starts=16, gradient_updates=1, per=True)
        self.support = LinearSupport(num_objectives=3, epsilon=None, verbose=False)
        self.iterations = 0

    def run_iteration(self):
        from morl_baselines.common.evaluation import policy_evaluation_mo
        a, s = self.agent, self.support
        a.set_weight_support(s.get_weight_support())
        was = a.use_gpi
        a.use_gpi = True
        weight = s.next_weight(algo='gpi-ls', gpi_agent=a, env=self.selection_env, rep_eval=1)
        a.use_gpi = was
        if weight is None:
            return None
        weights = s.get_weight_support()+s.get_corner_weights(top_k=4)+[weight]
        a.train_iteration(total_timesteps=128, weight=weight, weight_support=weights,
            change_weight_every_episode=True, eval_env=self.selection_env, reset_num_timesteps=False)
        for w in weights:
            s.add_solution(policy_evaluation_mo(a, self.selection_env, w, rep=1)[3], w)
        self.iterations += 1
        return weight

    def state_dict(self):
        a = self.agent
        return copy.deepcopy(dict(policy=a.policy.state_dict(), target_policy=a.target_policy.state_dict(),
            q_nets=[n.state_dict() for n in a.q_nets], target_q_nets=[n.state_dict() for n in a.target_q_nets],
            policy_optimizer=a.policy_optim.state_dict(), q_optimizer=a.q_optim.state_dict(),
            replay=a.replay_buffer, support=vars(self.support), weight_support=a.weight_support,
            use_gpi=a.use_gpi, global_step=a.global_step, num_episodes=a.num_episodes, n_updates=a._n_updates,
            agent_rng=a.np_random.bit_generator.state, rng=rng(), ledger=self.ledger.snapshot(),
            iterations=self.iterations, env_rng=self.env.unwrapped.np_random.bit_generator.state,
            action_rng=self.env.action_space.np_random.bit_generator.state,
            selection_rng=self.selection_env.unwrapped.np_random.bit_generator.state,
            selection_action_rng=self.selection_env.action_space.np_random.bit_generator.state))

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        s = torch.load(path, weights_only=False)
        a = self.agent
        for key in ('policy', 'target_policy'):
            getattr(a, key).load_state_dict(s[key])
        for key in ('q_nets', 'target_q_nets'):
            for net, state in zip(getattr(a, key), s[key]):
                net.load_state_dict(state)
        a.policy_optim.load_state_dict(s['policy_optimizer'])
        a.q_optim.load_state_dict(s['q_optimizer'])
        a.replay_buffer = s['replay']
        self.support.__dict__.update(s['support'])
        a.set_weight_support(s['weight_support'])
        a.use_gpi = s['use_gpi']
        a.global_step, a.num_episodes, a._n_updates = s['global_step'], s['num_episodes'], s['n_updates']
        a.np_random.bit_generator.state = s['agent_rng']
        self.iterations = s['iterations']
        for key in ('training', 'selection', 'final_evaluation'):
            setattr(self.ledger, key, s['ledger'][key+'_interactions'])
        self.env.unwrapped.np_random.bit_generator.state = s['env_rng']
        self.env.action_space.np_random.bit_generator.state = s['action_rng']
        self.selection_env.unwrapped.np_random.bit_generator.state = s['selection_rng']
        self.selection_env.action_space.np_random.bit_generator.state = s['selection_action_rng']
        restore_rng(s['rng'])

    def close(self):
        self.env.close()
        self.selection_env.close()


def replay_equal(a, b):
    """Native replay objects are compared by their complete numerical contents."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys()==b.keys() and all(replay_equal(a[k], b[k]) for k in a)
    if hasattr(a, '__dict__') and not isinstance(a, torch.Tensor):
        return type(a) is type(b) and replay_equal(vars(a), vars(b))
    return same(a, b)


def morl(side, seed, output, child=False):
    from libmoon.solver.morl.gpils_workflow import GPILSTraining
    tick = time.perf_counter()
    if side == 'libmoon':
        obj = GPILSTraining('MO-Hopper-v3', seed, timesteps_per_iteration=128,
            selection_episodes=1, net_arch=(32,32), buffer_size=512, batch_size=16,
            learning_starts=16, gradient_updates=1, per=True)
    else:
        obj = NativeGPI(seed)
    init_seconds = time.perf_counter()-tick
    try:
        if child:
            tick = time.perf_counter()
            if side == 'libmoon':
                obj.close()
                obj = GPILSTraining.load(output/'boundary.pt')
            else:
                obj.load(output/'boundary.pt')
            loaded = time.perf_counter()-tick
            before = obj.ledger.snapshot()
            assert replay_equal(obj.state_dict(), torch.load(output/'boundary-state.pt', weights_only=False))
            tick = time.perf_counter()
            obj.run_iteration()
            elapsed = time.perf_counter()-tick
            assert replay_equal(obj.state_dict(), torch.load(output/'expected.pt', weights_only=False))
            delta = {k:v-before[k] for k,v in obj.ledger.snapshot().items()}
            return dict(exact=True, load_seconds=loaded, replay_seconds=elapsed, control_interactions=delta)
        torch.save(obj.agent.policy.state_dict(), output/'initial.pt')
        update_seconds = save_seconds = 0.
        for iteration in range(2):
            tick = time.perf_counter()
            assert obj.run_iteration() is not None
            update_seconds += time.perf_counter()-tick
            tick = time.perf_counter()
            obj.save(output/('boundary.pt' if iteration==0 else 'final.pt'))
            save_seconds += time.perf_counter()-tick
            torch.save(obj.state_dict(), output/('boundary-state.pt' if iteration==0 else 'expected.pt'))
        assert obj.agent.global_step == 256 and obj.agent._n_updates > 0
        torch.save(dict(policy=obj.agent.policy.state_dict(), target_policy=obj.agent.target_policy.state_dict(),
            q_nets=[n.state_dict() for n in obj.agent.q_nets],
            target_q_nets=[n.state_dict() for n in obj.agent.target_q_nets],
            policy_optimizer=obj.agent.policy_optim.state_dict(), q_optimizer=obj.agent.q_optim.state_dict(),
            support=copy.deepcopy(vars(obj.support)), ledger=obj.ledger.snapshot(), n_updates=obj.agent._n_updates), output/'numerical.pt')
        official = None
        if side == 'upstream':
            tick = time.perf_counter()
            obj.agent.save(save_dir=str(output), filename='official-native', save_replay_buffer=True)
            official_save = time.perf_counter()-tick
            fresh = NativeGPI(seed+200)
            try:
                tick = time.perf_counter()
                fresh.agent.load(str(output/'official-native.tar'))
                official_load = time.perf_counter()-tick
                artifact = torch.load(output/'official-native.tar', weights_only=False)
                official = dict(save_seconds=official_save, load_seconds=official_load,
                    checkpoint_bytes=(output/'official-native.tar').stat().st_size,
                    saved_keys=sorted(artifact),
                    actor_exact=same(obj.agent.policy.state_dict(), fresh.agent.policy.state_dict()),
                    target_actor_exact=same(obj.agent.target_policy.state_dict(), fresh.agent.target_policy.state_dict()),
                    restored_global_step=fresh.agent.global_step, original_global_step=obj.agent.global_step,
                    restored_support_solutions=len(fresh.support.ccs), original_support_solutions=len(obj.support.ccs))
            finally:
                fresh.close()
        return dict(init_seconds=init_seconds, compute_seconds=update_seconds, save_seconds=save_seconds,
            checkpoint_bytes=(output/'final.pt').stat().st_size, interactions=obj.ledger.snapshot(),
            native_updates=obj.agent._n_updates, prioritized_replay=True, official_api=official)
    finally:
        obj.close()


def worker(args):
    output = WORK / f'{args.group}-{args.side}-seed{args.seed}'
    if not args.child:
        output.mkdir(exist_ok=False)
    imports = time.perf_counter()-IMPORT_STARTED
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1, user_api='blas'):
        warnings.simplefilter('always')
        if args.group in ('hv1', 'hv2'):
            result = psl(args.group, args.side, args.seed, output, args.child)
        elif args.group == 'qlogehvi':
            result = mobo(args.side, args.seed, output, args.child)
        else:
            result = morl(args.side, args.seed, output, args.child)
        result.update(status='PASS', group=args.group, side=args.side, seed=args.seed,
            initial_numpy_torch_import_seconds=imports, process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            pools=threadpool_info(), cwd=str(Path.cwd()), python=sys.executable,
            warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in caught])
        assert all(p['num_threads']==1 for p in result['pools']), result['pools']
    write(output/('RECOVERY.json' if args.child else 'RESULT.json'), result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('warnings', 'pools')}, ensure_ascii=False), flush=True)


def supervisor():
    WORK.mkdir(exist_ok=True)
    if not (WORK/'initial-re21.npz').exists():
        p = task()
        design = torch.quasirandom.SobolEngine(4, scramble=True, seed=91).draw(8).double().numpy()
        physical = p.lbound+design*(p.ubound-p.lbound)
        np.savez(WORK/'initial-re21.npz', unit_x=design, x=physical, y=p.evaluate(physical))
        write(WORK/'INITIAL_FIXTURE_COST.json', dict(objective_vectors=8, task='LibMOON normalized RE21', shared_by_all_qlog_paths=True))
    for group in ('hv1', 'hv2', 'qlogehvi', 'gpils'):
        for seed in range(3):
            for side in (('libmoon', 'upstream') if seed%2==0 else ('upstream', 'libmoon')):
                for child in (False, True):
                    receipt = WORK/f'{group}-{side}-seed{seed}'/('RECOVERY.json' if child else 'RESULT.json')
                    if receipt.exists() and json.loads(receipt.read_text())['status'] == 'PASS':
                        print('REUSE '+str(receipt), flush=True)
                        continue
                    cmd = [sys.executable, '-I', str(Path(__file__).resolve()), '--output', str(WORK),
                           '--author-source', str(AUTHOR), '--group', group, '--side', side, '--seed', str(seed)]
                    if child:
                        cmd.append('--child')
                    name=f'{group}-{side}-seed{seed}'+('-recovery' if child else '')
                    print('START '+name, flush=True)
                    with (WORK/(name+'.log')).open('w') as log:
                        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
                    if completed.returncode:
                        write(WORK/(name+'-FAILURE.json'), dict(returncode=completed.returncode, log=name+'.log'))
                        raise RuntimeError('Comparison worker failed: '+name)
                    print('DONE '+name, flush=True)
    write(WORK/'VERSIONS.json', {p:metadata.version(p) for p in ('libmoon','torch','numpy','scipy','botorch','gpytorch','morl-baselines','gymnasium','mujoco')})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--author-source', type=Path, required=True,
                        help='Pinned hvpsl/hvpsl directory containing psl_main.py; not redistributed')
    parser.add_argument('--group', choices=['hv1','hv2','qlogehvi','gpils'])
    parser.add_argument('--side', choices=['libmoon','upstream'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--child', action='store_true')
    args=parser.parse_args()
    WORK=args.output.resolve()
    AUTHOR=args.author_source.resolve()
    if args.group:
        try:
            worker(args)
        except BaseException:
            print(traceback.format_exc(), flush=True)
            raise
    else:
        supervisor()
