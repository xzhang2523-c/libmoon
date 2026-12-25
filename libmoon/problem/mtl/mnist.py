'''
    This file define the MO-Mnist problem as first proposed in Pareto multitask learning in Section 6.1.
'''
import matplotlib.pyplot as plt
import torch

from libmoon.util.constant import root_name
from libmoon.problem.mtl.loaders.multimnist_loader import MultiMNISTData
from libmoon.problem.mtl.objectives import CrossEntropyLoss
from libmoon.model.lenet import MultiLeNet
from libmoon.util.prefs import get_prefs
from libmoon.util.constant import FONT_SIZE

from libmoon.solver.gradient import EPOCore, PMGDACore, GradHVCore
from libmoon.solver.gradient.methods.core.core_solver import MGDAUBCore
from libmoon.util.gradient import get_grads_from_model, numel_params


from libmoon.util.constant import is_pref_based

loss_1 = CrossEntropyLoss(label_name='labels_l', logits_name='logits_l')
loss_2 = CrossEntropyLoss(label_name='labels_r', logits_name='logits_r')

from tqdm import tqdm
import numpy as np
from numpy import array
import os

import itertools


class MultiMnistProblem:

    # How to train at the same time.
    def __init__(self, args, prefs=None, *, dataset=None, test_dataset=None):
        """Retained legacy network/update loop with explicit data and preferences.

        Training does not open test data. Supply ``test_dataset`` explicitly
        when a caller needs the legacy test loader. Prefer the documented
        modern trainers for complete epoch-boundary checkpoint recovery.
        """
        self.args = args
        if args.solver not in ('agg', 'mgda', 'epo', 'pmgda', 'gradhv'):
            raise ValueError('Legacy MultiMNIST supports agg/LS, mgda, epo, pmgda or gradhv')
        if args.solver == 'agg' and getattr(args, 'agg_mtd', 'ls') != 'ls':
            raise ValueError('Legacy aggregation supports LS only')
        self.n_prob = args.n_prob
        if isinstance(self.n_prob, bool) or not isinstance(self.n_prob, int) or self.n_prob < 1:
            raise ValueError('n_prob must be a positive integer')
        self.prefs = self._preferences(get_prefs(self.n_prob, 2, clip_eps=.1, dtype='numpy') if prefs is None else prefs)
        self.dataset = (MultiMNISTData(getattr(args, 'problem', 'mnist'), 'train',
                                      root=getattr(args, 'data_root', None)) if dataset is None else dataset)
        self.loader = torch.utils.data.DataLoader(self.dataset, batch_size=self.args.batch_size,
                                                  shuffle=getattr(args, 'shuffle', True),
                                                  num_workers=0)
        self.dataset_test = test_dataset
        self.loader_test = (None if test_dataset is None else torch.utils.data.DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0))

        self.lr = args.lr
        self.model_arr = [MultiLeNet([1, 36, 36]) for _ in range(self.args.n_prob)]
        num_params = numel_params(self.model_arr[0])
        print('num_params: ', num_params)
        for model in self.model_arr:
            model.to(args.device)

        self.is_pref_flag = is_pref_based(args.solver)
        if self.is_pref_flag:
            self.optimizer_arr = [torch.optim.Adam(self.model_arr[idx].parameters(), lr=self.lr) for idx in
                                  range(self.n_prob)]
        else:
            self.set_core_solver = GradHVCore(2, num_params, 'mnist', ref_point=getattr(args, 'ref_point', None))
            params = [model.parameters() for model in self.model_arr]
            self.set_optimizer = torch.optim.Adam(itertools.chain(*params), lr=self.lr)

    def _preferences(self, prefs):
        prefs = np.asarray(prefs, dtype=np.float64)
        if (prefs.shape != (self.n_prob, 2) or not np.isfinite(prefs).all() or (prefs < 0).any()
                or not np.allclose(prefs.sum(1), 1., atol=1e-8, rtol=0)):
            raise ValueError('One finite two-task simplex preference per model is required')
        return prefs


    def optimize(self, prefs=None):

        if prefs is not None:
            self.prefs = self._preferences(prefs)
        if not len(self.dataset):
            raise ValueError('Cannot train an empty dataset')
        if self.args.solver in ('epo', 'pmgda'):
            core_type = EPOCore if self.args.solver == 'epo' else PMGDACore
            self.core_solver_arr = [core_type(numel_params(model), self.prefs[i:i+1])
                                    for i, model in enumerate(self.model_arr)]
        elif self.args.solver == 'mgda':
            self.core_solver_arr = [MGDAUBCore() for _ in self.model_arr]

        loss_all = []
        for _ in tqdm(range(self.args.num_epoch)):
            batch_sizes = []
            if self.is_pref_flag:
                loss_hostory = [ [] for i in range(self.n_prob) ]
            else:
                loss_hostory = []

            for data in self.loader:
                data_ = {k: v.to(self.args.device) for k, v in data.items()}
                batch_sizes.append(len(data_['data']))
                # pref based mtd
                if self.is_pref_flag:
                    for pref_idx, (pref, model, optimizer) in enumerate(
                            zip(self.prefs, self.model_arr, self.optimizer_arr)):

                        logits_dict = self.model_arr[pref_idx](data_)
                        logits_dict['labels_l'] = data_['labels_l']
                        logits_dict['labels_r'] = data_['labels_r']

                        l1 = loss_1(logits_dict['logits_l'], **data_)
                        l2 = loss_2(logits_dict['logits_r'], **data_)

                        l_contains_grad = [l1, l2]

                        # here for different methods, the needed information is not enough.
                        if self.args.solver == 'agg':
                            pass
                        else:
                            G = get_grads_from_model(l_contains_grad, model)
                            l1_np = np.array(l1.cpu().detach().numpy(), copy=True)
                            l2_np = np.array(l2.cpu().detach().numpy(), copy=True)
                            losses = torch.stack([l1.detach(), l2.detach()])

                        if self.args.solver == 'agg':
                            alpha = torch.as_tensor(pref, dtype=l1.dtype, device=l1.device)

                        else:
                            alpha = self.core_solver_arr[pref_idx].get_alpha(Jacobian=G, losses=losses, idx=0)
                            alpha = torch.as_tensor(alpha, dtype=l1.dtype, device=l1.device)

                        self.optimizer_arr[pref_idx].zero_grad()
                        (alpha[0] * l1 + alpha[1] * l2).backward()
                        self.optimizer_arr[pref_idx].step()
                        l1_np = np.array(l1.cpu().detach().numpy(), copy=True)
                        l2_np = np.array(l2.cpu().detach().numpy(), copy=True)
                        loss_hostory[pref_idx].append([l1_np, l2_np])

                else:
                    # set based method is more complicated.
                    losses = [0,] * self.n_prob
                    losses_ts = [0] * self.n_prob

                    for model_idx, model in enumerate(self.model_arr):
                        logits_dict = self.model_arr[model_idx](data_)
                        logits_dict['labels_l'] = data_['labels_l']
                        logits_dict['labels_r'] = data_['labels_r']
                        l1 = loss_1(logits_dict['logits_l'], **data_)
                        l2 = loss_2(logits_dict['logits_r'], **data_)

                        losses_ts[model_idx] = torch.stack([l1, l2])
                        l1_np, l2_np = np.array(l1.cpu().detach().numpy(), copy=True), np.array(l2.cpu().detach().numpy(), copy=True)
                        losses[model_idx] = [l1_np, l2_np]

                    losses_ts = torch.stack(losses_ts)
                    losses = np.array(losses)
                    alpha = torch.as_tensor(self.set_core_solver.get_alpha_array(losses),
                                            dtype=losses_ts.dtype, device=self.args.device)
                    self.set_optimizer.zero_grad()
                    torch.sum(alpha * losses_ts).backward()
                    self.set_optimizer.step()
                    loss_hostory.append(losses)

            loss_hostory = np.array(loss_hostory)
            if self.is_pref_flag:
                loss_history_mean = np.average(loss_hostory, axis=1, weights=batch_sizes)
            else:
                loss_history_mean = np.average(loss_hostory, axis=0, weights=batch_sizes)
            loss_all.append(loss_history_mean)

        return loss_all





if __name__ == '__main__':

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--problem', default='mnist', type=str)  # For attribute in args, we all call problem.
    parser.add_argument('--data-root', default=None, type=str)
    parser.add_argument('--split', default='train', type=str)
    parser.add_argument('--batch_size', default=512, type=int)
    parser.add_argument('--shuffle', default=True, type=bool)
    parser.add_argument('--lr', default=1e-2, type=float)
    parser.add_argument('--num_epoch', default=1, type=int)
    parser.add_argument('--use-cuda', default=True, type=bool)
    parser.add_argument('--agg-mtd', default='ls', type=str)   # This att is only valid when args.solver=agg.
    parser.add_argument('--solver', default='agg', type=str)
    parser.add_argument('--n-obj', default=2, type=int)   # This att is only valid when args.solver=agg.
    parser.add_argument('--debug', default=True, type=bool)   # This att is only valid when args.solver=agg.

    args = parser.parse_args()
    args.is_pref_based = is_pref_based(args.solver)
    if torch.cuda.is_available() and args.use_cuda:
        args.device = torch.device("cuda")  # Use the GPU
        print('cuda is available')
    else:
        args.device = torch.device("cpu")  # Use the CPU
        print('cuda is not available')


    prefs = get_prefs(n_prob=11, n_obj=2, clip_eps=0.1, dtype='numpy')
    args.n_prob = len(prefs)
    problem = MultiMnistProblem(args, prefs)

    loss_history = problem.optimize()
    loss_history = np.array(loss_history)
    final_solution = loss_history[-1,:,:]

    for idx in range(loss_history.shape[0]):
        if idx==0:
            plt.plot(loss_history[:,idx,0], loss_history[:,idx,1], 'o-', label='pref {}'.format(idx))
        else:
            plt.plot(loss_history[:,idx,0], loss_history[:,idx,1], 'o-')



    plt.plot(final_solution[:,0], final_solution[:,1], color='k', linewidth=3)
    plt.legend(fontsize=FONT_SIZE)
    # draw pref
    solution_norm = np.linalg.norm(final_solution, axis=1, keepdims=True)
    prefs_norm = prefs / np.linalg.norm(prefs, axis=1, keepdims=True) * np.max(solution_norm)

    if args.is_pref_based:
        for pref in prefs_norm:
            plt.plot([0, pref[0]], [0, pref[1]], color='k')


    plt.xlabel('$L_1$', fontsize=FONT_SIZE)
    plt.ylabel('$L_2$', fontsize=FONT_SIZE)

    folder_name = os.path.join( root_name, 'output', args.problem, args.solver)
    os.makedirs(folder_name, exist_ok=True)
    fig_name = os.path.join(folder_name, 'final_solution.svg')
    plt.savefig(fig_name)


    plt.title('{}_{}'.format(args.problem, args.solver), fontsize= FONT_SIZE )

    print('saved in ', fig_name)

    plt.show()
