# Chen et al. Efficient Pareto Manifold Learning with Low-Rank Structure. ICML. 2024.
# Zhong et al. Panacea: Pareto Alignment via Preference Adaptation for LLMs. ArXiv. 2024.

import torch
from libmoon.problem.synthetic.vlmop import VLMOP1, VLMOP2
from tqdm import tqdm
from libmoon.util.prefs import get_random_prefs, get_uniform_pref
from libmoon.util.constant import get_agg_func
from matplotlib import pyplot as plt
from libmoon.util.constant import save_pickle, plot_loss, plot_fig_2d
import os
from libmoon.model.fair_model import FullyConnected
from libmoon.util.mtl import model_from_dataset, mtl_dim_dict, mtl_setting_dict
from libmoon.util.mtl import get_dataset, get_mtl_prefs
from libmoon.problem.mtl.objectives import from_name
import numpy as np
from torch.nn import functional as F
from torch import nn


class TabularLoRANetwork(torch.nn.Module):
    """The existing M1/rank-5 network, constructible without training data."""
    def __init__(self, input_dim):
        super().__init__()
        self.base_model = FullyConnected((input_dim,))
        self.params = list(self.base_model.parameters())
        self.params_shape = [p.shape for p in self.params]
        self.free_rank = 5
        scale = 1e-3
        self.A1 = torch.nn.Parameter(
            torch.nn.init.kaiming_uniform_(torch.empty(self.params_shape[0][0], self.free_rank)) * scale)
        self.B1 = torch.nn.Parameter(
            torch.nn.init.kaiming_uniform_(torch.empty(self.free_rank, self.params_shape[0][1])) * scale)
        self.A2 = torch.nn.Parameter(
            torch.nn.init.kaiming_uniform_(torch.empty(self.params_shape[2][0], self.free_rank)) * scale)
        self.B2 = torch.nn.Parameter(
            torch.nn.init.kaiming_uniform_(torch.empty(self.free_rank, self.params_shape[2][1])) * scale)

    def forward(self, x, prefs):
        # params = list(self.base_model.parameters())
        # x = x @ (prefs[0] * torch.matmul(self.A1, self.B1) + params[0]).T + params[1]
        # x = F.relu(x)
        # x = x @ (prefs[0] * torch.matmul(self.A2, self.B2) + params[2]).T + params[3]
        # x = F.relu(x)
        # x = x @ params[4].T + params[5]
        params = list(self.base_model.parameters())

        pref_A1B1 = prefs[0] * torch.matmul(self.A1, self.B1)
        pref_A2B2 = prefs[0] * torch.matmul(self.A2, self.B2)

        # Cache the transposed parameter matrices
        params_T = [p.T if p.ndim == 2 else p for p in params]

        # First layer
        x = x @ (pref_A1B1 + params[0]).T + params[1]
        x = F.relu(x, inplace=True)

        # Second layer
        x = x @ (pref_A2B2 + params[2]).T + params[3]
        x = F.relu(x, inplace=True)

        # Output layer
        x = x @ params_T[4] + params[5]

        # res = {}
        # res['logits'] = x.squeeze()
        return {
            'logits': x.squeeze(-1)
            }


class MTLPSLLoRAModel(TabularLoRANetwork):
    def __init__(self, problem_name, step_size=1e-3, batch_size=128, solver_name='agg_mtche', data_root=None, compas_features=None, credit_features=None):
        if problem_name not in ('adult', 'credit', 'compass'):
            raise ValueError('MTLPSLLoRAModel supports adult, credit, and compass')
        dataset = get_dataset(problem_name, data_root=data_root, compas_features=compas_features, credit_features=credit_features)
        super().__init__(dataset.x.shape[1])
        self.step_size = step_size
        self.problem_name = problem_name
        self.data_root = data_root
        self.compas_features = compas_features
        self.credit_features = credit_features
        self.dataset = dataset
        self.train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.settings = mtl_setting_dict[problem_name]
        self.batch_size = batch_size
        self.optimizer = torch.optim.Adam(self.parameters(), lr=step_size)
        self.obj_arr = from_name(self.settings['objectives'], dataset.task_names())
        self.n_obj = 2
        self.agg_name = solver_name.split('_')[-1]

    def save_bundle(self, path, threshold=.5):
        """Export fitted preprocessing and inference weights without the CSV."""
        from libmoon.model.tabular_predictor import save_tabular_bundle
        return save_tabular_bundle(self, path, threshold=threshold)

    def optimize(self, epoch):
        self.train()
        device = next(self.parameters()).device
        loss_epoch = []
        for epoch_idx in tqdm(range(epoch)):
            loss_batch = []
            for batch_idx, batch in enumerate(self.train_loader):
                batch = {key: value.to(device) for key, value in batch.items()}
                prefs = get_random_prefs(1, self.n_obj).squeeze().to(device)
                # param_list = nn.ParameterList(weight)
                # self.set_pref(prefs)
                self.optimizer.zero_grad()
                logits = self.forward(batch['data'], prefs)
                loss_vec = torch.stack([obj(logits['logits'], **batch) for obj in self.obj_arr])
                loss = get_agg_func(self.agg_name)(torch.atleast_2d(loss_vec), torch.atleast_2d(prefs))
                loss.backward()
                self.optimizer.step()
                loss_batch.append(loss.clone().detach().item())
                # print('A1 norm :{}'.format(torch.norm(self.A1)))
                # print('B1 norm :{}'.format(torch.norm(self.B1)))
                # print('A2 norm :{}'.format(torch.norm(self.A2)))
                # print('B2 norm :{}'.format(torch.norm(self.B2)))
            loss_epoch.append(np.mean(loss_batch))
        return loss_epoch

    def predict(self, prefs_batch, split='test', batch_size=None):
        """Return whole-split logits and aligned labels, groups and CSV row indices.

        NumPy output has logits shaped (n_preferences, n_rows). Row indices are
        zero-based data-row positions in the original CSV, before COMPAS filtering.
        Prediction restores the model's previous training/evaluation mode.
        """
        dataset = self.dataset if split == 'train' else get_dataset(
            self.problem_name, type=split, data_root=self.data_root, compas_features=self.compas_features,
            credit_features=getattr(self, 'credit_features', None))
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size if batch_size is None else batch_size)
        device = next(self.parameters()).device
        prefs_batch = torch.as_tensor(prefs_batch, dtype=next(self.parameters()).dtype, device=device)
        if prefs_batch.ndim != 2 or prefs_batch.shape[1] != self.n_obj or len(prefs_batch) == 0:
            raise ValueError('Expected nonempty preferences with shape (n_preferences, 2)')
        if not torch.isfinite(prefs_batch).all():
            raise ValueError('Preferences must be finite')
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                predictions = []
                for pref in prefs_batch:
                    logits = torch.cat([self.forward(batch['data'].to(device), pref)['logits'] for batch in loader])
                    predictions.append(logits.cpu().numpy())
                return dict(logits=np.stack(predictions), labels=dataset.y.numpy().copy(),
                            sensitive=dataset.s.numpy().copy(), row_indices=dataset.row_indices.copy())
        finally:
            self.train(was_training)

    def evaluate(self, prefs_batch, split='test', batch_size=None):
        """Evaluate historical training objectives over whole-split predictions.

        These are nonlinear surrogates; averaging minibatch values is incorrect.
        Use evaluate_fairness for hard-prediction group-conditional rates and gaps.
        """
        prediction = self.predict(prefs_batch, split=split, batch_size=batch_size)
        device = next(self.parameters()).device
        batch = dict(labels=torch.as_tensor(prediction['labels'], device=device),
                     sensible_attribute=torch.as_tensor(prediction['sensitive'], device=device))
        with torch.no_grad():
            return np.asarray([torch.stack([obj(torch.as_tensor(logits, device=device), **batch)
                                           for obj in self.obj_arr]).cpu().numpy()
                               for logits in prediction['logits']])

    def evaluate_fairness(self, prefs_batch, split='test', batch_size=None, threshold=0.5):
        """Return one binary fairness report per preference; never tune threshold."""
        from libmoon.metrics.fairness import binary_fairness_report
        prediction = self.predict(prefs_batch, split=split, batch_size=batch_size)
        return [binary_fairness_report(logits, prediction['labels'], prediction['sensitive'],
                                       threshold=threshold) for logits in prediction['logits']]


class SimplePSLLoRAModel(torch.nn.Module):
    def __init__(self, n_obj, n_var, step_size=1e-3):
        super(SimplePSLLoRAModel, self).__init__()
        # self.n_tasks = n_tasks
        self.lr = step_size
        self.n_obj = n_obj
        self.n_var = n_var
        self.Theta = torch.nn.Parameter(torch.rand(n_obj + 1, n_var))
        self.optimizer = torch.optim.Adam([self.Theta], lr=self.lr)

    def forward(self, prefs):
        gen_theta = torch.cat((torch.ones(len(prefs), 1),
                               torch.tensor(prefs).clone().detach()), dim=1)
        variable = torch.matmul(gen_theta, self.Theta)
        return variable

    def optimize(self, problem, epoch):
        self.problem = problem
        loss_arr = []
        loss_history = []
        for epoch_idx in tqdm(range(epoch)):
            # self.optimizer.zero_grad()
            prefs = get_random_prefs(128, self.n_obj)
            variable = self.forward(prefs)
            objective = problem.evaluate(variable)
            agg_func = get_agg_func('mtche')
            agg_val = agg_func(objective, prefs)
            self.optimizer.zero_grad()
            loss = torch.mean(agg_val)
            loss.backward()
            self.optimizer.step()
            loss_arr.append(loss.clone().detach().item())
        return loss_arr

    def evaluate(self, prefs):
        variable = self.forward(prefs)
        objective = self.problem.evaluate(variable)
        objective_np = objective.clone().detach().numpy()
        variable_np = variable.clone().detach().numpy()
        return objective_np, variable_np


def evaluate_synthetic(problem, model):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=10000)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--step-size', type=float, default=1e-3)
    parser.add_argument('--n-obj', type=int, default=2)
    parser.add_argument('--n-var', type=int, default=2)
    args = parser.parse_args()
    problem = VLMOP1(n_var=args.n_var, n_obj=args.n_obj)
    psl_model = SimplePSLLoRAModel(n_var=args.n_var, n_obj=args.n_obj, step_size=args.step_size)
    loss_arr = psl_model.optimize(problem, args.epoch)

    uniform_prefs = get_uniform_pref(n_prob=10, n_obj=args.n_obj)
    objective_np, variable_np = psl_model.evaluate(uniform_prefs)
    plt.scatter(objective_np[:, 0], objective_np[:, 1])

    folder_name = os.path.join("results", "lora", problem.problem_name)
    os.makedirs(folder_name, exist_ok=True)
    res = {}
    res['y'] = objective_np
    res['loss'] = loss_arr
    res['prefs'] = uniform_prefs
    plot_loss(folder_name=folder_name, loss_arr=loss_arr)
    save_pickle(folder_name=folder_name, res=res)
    plot_fig_2d(folder_name=folder_name, loss=objective_np, prefs=uniform_prefs)


if __name__ == '__main__':
    '''
        Evaluate the performance on fairness classification problem.
    '''
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=400)
    parser.add_argument('--eval-num', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--step-size', type=float, default=1e-3)
    parser.add_argument('--n-obj', type=int, default=2)
    parser.add_argument('--problem-name', type=str, default='adult')
    parser.add_argument('--data-root', help='Directory containing the tabular datasets')
    parser.add_argument('--solver-name', type=str, default='agg_mtche')

    args = parser.parse_args()
    psl_model = MTLPSLLoRAModel(problem_name=args.problem_name, step_size=args.step_size,
                                batch_size=args.batch_size, solver_name=args.solver_name,
                                data_root=args.data_root)
    print('Training...')
    history = psl_model.optimize(epoch=args.epoch)
    print('Evaluating...')
    uniform_prefs = get_uniform_pref(n_prob=args.eval_num, n_obj=psl_model.n_obj)
    eval_res = psl_model.evaluate(uniform_prefs)
    folder_name = os.path.join("results", "lora", args.problem_name)
    os.makedirs(folder_name, exist_ok=True)

    res = {}
    res['y'] = eval_res
    res['loss'] = history
    res['prefs'] = uniform_prefs

    plot_loss(folder_name=folder_name, loss_arr=res['loss'])
    save_pickle(folder_name=folder_name, res=res)
    plot_fig_2d(folder_name=folder_name, loss=res['y'], prefs=uniform_prefs, axis_equal=False, line=True)
