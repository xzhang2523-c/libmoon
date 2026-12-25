"""Two-objective finite MOO on the known-task CIFAR-100 network.

The objectives are means of per-task cross entropy for two disjoint task
groups. LS and Tche accept scalarization weights; PMGDA accepts an objective
ray and applies the library's core to the complete shared and private network.
"""
import copy
import numpy as np
import torch

from libmoon.model.cifar100_training import CIFAR100Trainer, task_losses
from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore, constraint
from libmoon.solver.gradient.methods.epo_solver import EPOCore
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.util.ray_boundary import ray_band_state
from libmoon.util.scalarization import ls, tche


ANIMALS_PEOPLE = (0, 1, 7, 8, 11, 12, 13, 14, 15, 16)
PLANTS_OBJECTS_SCENES = (2, 3, 4, 5, 6, 9, 10, 17, 18, 19)


def group_losses(losses, groups=(ANIMALS_PEOPLE, PLANTS_OBJECTS_SCENES)):
    if losses.ndim != 1 or len(losses) != 20 or not torch.isfinite(losses).all():
        raise ValueError('A finite loss for each of the twenty tasks is required')
    if len(groups) != 2 or any(not g for g in groups):
        raise ValueError('Two nonempty groups are required')
    flat=[int(v) for group in groups for v in group]
    if sorted(flat) != list(range(20)) or len(set(flat)) != 20:
        raise ValueError('The groups must partition all twenty tasks')
    return torch.stack([losses[list(group)].mean() for group in groups])


class CIFAR100GroupedMOO(CIFAR100Trainer):
    """Recoverable epoch-boundary training of one model and one condition.

    The PMGDA correction guard checks its actual Adam proposal on the same
    batch. If necessary it backtracks that proposal, then falls back to the
    same core-weighted gradient. Adam moments retain the original proposal.
    The guard does not assert held-out preference satisfaction.
    """
    def __init__(self, method, seed, preference=None, *, device='cpu', per_task_batch=10,
                 learning_rate=.001, model=None):
        if method not in ('ls','tche','pmgda','mgda','epo'):
            raise ValueError('Supported grouped MOO methods: ls, tche, pmgda, mgda, epo')
        if method=='mgda':
            if preference is not None:raise ValueError('MGDA has no preference; pass None')
            values=None
        else:
            values=np.asarray(preference,dtype=np.float64)
            if values.shape != (2,) or not np.isfinite(values).all() or (values<=0).any() or not np.isclose(values.sum(),1.,rtol=0,atol=1e-12):
                raise ValueError('Preference must be a strictly positive two-element simplex vector')
        self.group_method=method
        self.preference=None if values is None else values.tolist()
        super().__init__('ls',seed,device=device,per_task_batch=per_task_batch,
                         learning_rate=learning_rate,n_tasks=20,model=model)
        self.pmgda=(PMGDACore(sum(p.numel() for p in self.model.parameters()),
                     torch.tensor([self.preference],device=self.device,dtype=torch.float32))
                    if method=='pmgda' else None)
        self.group_diagnostics=dict(correction_updates=0,backtracks=0,fallback_updates=0,
                                    correction_trial_forwards=0,group_gradient_reverse_calls=0)
        self.epo=(EPOCore(sum(p.numel() for p in self.model.parameters()),
                         torch.tensor([self.preference],device=self.device,dtype=torch.float32))
                  if method=='epo' else None)
        if method in ('mgda','epo'):
            self.group_diagnostics.update(core_updates=0,last_alpha=None)

    def config(self):
        result=super().config()
        result.update(grouped_moo=dict(method=self.group_method,preference=self.preference,
            groups=[list(ANIMALS_PEOPLE),list(PLANTS_OBJECTS_SCENES)],
            objective='mean_task_cross_entropy',
            preference_meaning=('none' if self.group_method=='mgda' else 'positive_target_ray'
                                if self.group_method in ('pmgda','epo') else 'scalarization_weight'),
            pmgda_parameters='shared_and_all_private_heads',
            pmgda_update='same_batch_adam_correction_guard.v1' if self.group_method=='pmgda' else None))
        if self.group_method in ('mgda','epo'):
            result['grouped_moo'].update(gradient_parameters='shared_and_all_private_heads',
                gradient_normalization='none',update='core_weighted_adam.v1',
                core='full_parameter_mgda' if self.group_method=='mgda' else 'EPOCore',
                lp_time_limit_ms=None)
        return result

    def step(self,x,task_ids,labels,*,auxiliary_batches=None):
        if auxiliary_batches is not None:raise ValueError('Auxiliary batches are not used')
        self._at_epoch_boundary=False
        self.model.train();self.optimizer.zero_grad(set_to_none=True)
        x=x.to(self.device);task_ids=task_ids.to(self.device);labels=labels.to(self.device)
        losses=task_losses(self.model,x,task_ids,labels)
        objectives=group_losses(losses)
        pref=(None if self.preference is None else
              torch.tensor(self.preference,dtype=objectives.dtype,device=self.device))
        params=list(self.model.parameters())
        solver_seconds=0.; trials=0; backtracks=0;fallback=False;active=False
        h_before=h_after=None; alpha=None
        if self.group_method in ('ls','tche'):
            scalar=(ls if self.group_method=='ls' else tche)(objectives[None,:],pref[None,:])[0]
        else:
            import time
            rows=[]
            for objective in objectives:
                grads=torch.autograd.grad(objective,params,retain_graph=True,allow_unused=True)
                rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1)
                                       for p,g in zip(params,grads)]))
            jac=torch.stack(rows)
            start=time.perf_counter()
            if self.group_method=='pmgda':
                before_prediction=self.pmgda.diagnostics['prediction_steps']
                alpha=self.pmgda.get_alpha(jac,objectives.detach(),0).to(objectives)
                active=self.pmgda.diagnostics['prediction_steps']==before_prediction
                h=constraint(objectives,pref).sum()
                h_before=ray_band_state(objectives,pref,self.pmgda.h_eps,float(h.detach()))[0]
                h_grads=torch.autograd.grad(h,params,retain_graph=True,allow_unused=True) if active else None
            else:
                alpha=(solve_mgda(jac) if self.group_method=='mgda' else
                       self.epo.get_alpha(jac,objectives.detach(),0)).to(objectives).detach()
                self.group_diagnostics['core_updates']+=1
                self.group_diagnostics['last_alpha']=alpha.cpu().tolist()
                if self.epo is not None:
                    lp=self.epo.epo_lp_arr[0]
                    self.group_diagnostics.update(epo_status=lp.last_status,epo_move=lp.last_move,
                                                  epo_failure_count=lp.failure_count)
            solver_seconds=time.perf_counter()-start
            scalar=(alpha*objectives).sum()
            self.group_diagnostics['group_gradient_reverse_calls']+=2
        if not torch.isfinite(scalar):raise FloatingPointError('Nonfinite grouped objective')
        scalar.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError('Missing or nonfinite grouped model gradient')
        before=[p.detach().clone() for p in params] if active else None
        self.optimizer.step()
        if active:
            proposal=[p.detach().clone() for p in params]
            slope=sum(float((g.double()*(p1.double()-p0.double())).sum())
                      for g,p0,p1 in zip(h_grads,before,proposal) if g is not None)
            accepted=False
            for trial in range(41):
                fraction=2.**(-trial)
                if trial:
                    with torch.no_grad():
                        for p,p0,p1 in zip(params,before,proposal):p.copy_(p0+fraction*(p1-p0))
                with torch.no_grad():
                    actual=group_losses(task_losses(self.model,x,task_ids,labels))
                    h_after=ray_band_state(actual,pref,self.pmgda.h_eps,
                                            float(constraint(actual,pref).sum()))[0]
                trials+=1
                if np.isfinite(h_after) and h_after<h_before and any(not torch.equal(p,p0) for p,p0 in zip(params,before)):
                    backtracks=trial;accepted=True;break
                if trial==0 and slope>=0:break
            if not accepted:
                grads=[p.grad.detach().clone() for p in params]
                descent=sum(float((g.double()*d.double()).sum()) for g,d in zip(h_grads,grads) if g is not None)
                if descent<=0:raise FloatingPointError('Core-weighted gradient is not a correction direction')
                for trial in range(41):
                    fraction=2.**(-trial)
                    with torch.no_grad():
                        for p,p0,g in zip(params,before,grads):p.copy_(p0-self.learning_rate*fraction*g)
                        actual=group_losses(task_losses(self.model,x,task_ids,labels))
                        h_after=ray_band_state(actual,pref,self.pmgda.h_eps,
                                                float(constraint(actual,pref).sum()))[0]
                    trials+=1
                    if np.isfinite(h_after) and h_after<h_before and any(not torch.equal(p,p0) for p,p0 in zip(params,before)):
                        backtracks+=trial;fallback=True;accepted=True;break
                if not accepted:raise FloatingPointError('No finite same-batch PMGDA correction step')
            self.group_diagnostics['correction_updates']+=1
            self.group_diagnostics['backtracks']+=backtracks
            self.group_diagnostics['fallback_updates']+=int(fallback)
            self.group_diagnostics['correction_trial_forwards']+=trials
        if any(not torch.isfinite(p).all() for p in params):raise FloatingPointError('Nonfinite grouped model')
        self.global_updates+=1
        return dict(global_update=self.global_updates,task_losses=losses.detach().cpu().tolist(),
            group_objectives=objectives.detach().cpu().tolist(),method_identity=self.group_method,
            preference=self.preference,device=str(self.device),solver_seconds=solver_seconds,
            alpha=None if alpha is None else alpha.detach().cpu().tolist(),correction=active,
            h_before=h_before,h_after=h_after,backtracks=backtracks,fallback=fallback,
            model_forwards=1+trials,model_backwards=3+int(active) if alpha is not None else 1,
            group_gradient_reverse_calls=2 if alpha is not None else 0)

    def train_epoch(self,dataset,*,on_update=None):
        observed=[]
        def relay(event):
            observed.append(event)
            if on_update:on_update(event)
        result=super().train_epoch(dataset,on_update=relay)
        result['group_objectives']=group_losses(torch.tensor(result['task_losses'],dtype=torch.float64)).tolist()
        result['grouped_moo']=copy.deepcopy(self.group_diagnostics)
        result['model_forwards']=sum(e['model_forwards'] for e in observed)
        result['model_backwards']=sum(e['model_backwards'] for e in observed)
        result['group_gradient_reverse_calls']=sum(e['group_gradient_reverse_calls'] for e in observed)
        return result

    def state_dict(self,context=None):
        result=super().state_dict(context)
        result['grouped_moo_diagnostics']=copy.deepcopy(self.group_diagnostics)
        if self.pmgda is not None:result['pmgda_diagnostics']=copy.deepcopy(self.pmgda.diagnostics)
        return result

    def load_checkpoint(self,path,*,expected_context=None):
        state=torch.load(path,map_location='cpu',weights_only=True)
        if 'grouped_moo_diagnostics' not in state:raise ValueError('Grouped MOO state is required')
        result=super().load_checkpoint(path,expected_context=expected_context)
        self.group_diagnostics=copy.deepcopy(state['grouped_moo_diagnostics'])
        if self.pmgda is not None:
            if 'pmgda_diagnostics' not in state:raise ValueError('PMGDA diagnostics are required')
            self.pmgda.diagnostics=copy.deepcopy(state['pmgda_diagnostics'])
        return result
