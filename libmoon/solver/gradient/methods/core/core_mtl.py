import matplotlib.pyplot as plt
from torch.utils import data
import torch
import numpy as np
from tqdm import tqdm

from libmoon.problem.mtl.objectives import from_name
from libmoon.util.mtl import model_from_dataset, mtl_dim_dict, mtl_setting_dict, get_dataset, numel
from libmoon.util.constant import get_agg_func, root_name
from libmoon.util.gradient import calc_gradients_mtl, flatten_grads, evaluate_mtl_objectives
from libmoon.model.hypernet import HyperNet, LeNetTarget
from libmoon.util.prefs import get_prefs
from libmoon.solver.gradient import EPOCore, PMGDACore


class GradBasePSLMTLSolver:
    def __init__(self, problem_name, batch_size, step_size, epoch, device, solver_name):
        self.step_size = step_size
        self.problem_name = problem_name
        self.epoch = epoch
        self.batch_size = batch_size
        self.device = device
        self.solver_name = solver_name
        self.kernel_size = (9, 5)
        train_dataset = get_dataset(self.problem_name, type='train')
        test_dataset = get_dataset(self.problem_name, type='test')
        self.train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                                                        num_workers=0)
        self.test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False,
                                                       num_workers=0)
        # For hypernetwork model, we have the hypernet and target network.
        self.hnet = HyperNet( kernel_size = self.kernel_size ).to(self.device)
        self.net = LeNetTarget( kernel_size = self.kernel_size ).to(self.device)
        num_param_hnet, num_param_net = numel(self.hnet), numel(self.net)
        print('Number of parameters in hnet: {:.2f}M, net: {:.2f}K'.format(num_param_hnet/1e6, num_param_net/1e3))
        self.optimizer = torch.optim.Adam(self.hnet.parameters(), lr=self.step_size)
        self.dataset = get_dataset(self.problem_name)
        self.settings = mtl_setting_dict[self.problem_name]
        self.obj_arr = from_name( self.settings['objectives'], self.dataset.task_names() )
        self.is_agg = self.solver_name.startswith('agg')
        self.agg_name = self.solver_name.split('_')[-1] if self.is_agg else None

    def solve(self):
        print('epoch', self.epoch)
        loss_epoch = []
        for epoch_idx in tqdm(range(self.epoch)):
            loss_batch = []
            for batch_idx, batch in enumerate(self.train_loader):
                ray = torch.from_numpy(
                    np.random.dirichlet((1, 1), 1).astype(np.float32).flatten()
                ).to(self.device)  # ray.shape (1,2), everytime, only sample one preference.
                for k, v in batch.items():
                    batch[k] = v.to(self.device)
                # batch['data'].shape: (batch_size, 1, 36, 36)
                self.hnet.train()
                self.optimizer.zero_grad()
                weights = self.hnet(ray)      # len(weights) = 10
                num_target = numel(weights)    # numel(weights) = 31910
                logits_l, logits_r = self.net(batch['data'], weights)
                logits_array = [logits_l, logits_r]
                loss_vec = torch.stack([obj(logits, **batch) for (logits,obj) in zip(logits_array, self.obj_arr)])
                if self.is_agg:
                    loss_vec = torch.atleast_2d(loss_vec)
                    ray = torch.atleast_2d(ray)
                    loss = torch.sum( get_agg_func(self.agg_name)(loss_vec, ray) )
                elif self.solver_name in ['epo', 'pmgda']:
                    # Calculate the Jacobian matrix.
                    grads_arr = [0,] * len(loss_vec)
                    for loss_idx, loss in enumerate(loss_vec):
                        weight_tensors = list(weights.values())
                        weight_keys = list(weights.keys())
                        # Compute the gradients with respect to the list of tensors
                        g_tuple = torch.autograd.grad(loss, weight_tensors, retain_graph=True)
                        # Reconstruct a dictionary for the gradients
                        dict_grad = dict(zip(weight_keys, g_tuple))
                        grad_list = dict_grad.values()
                        flat_grad = torch.cat([g.flatten() for g in grad_list])
                        grads_arr[loss_idx] = flat_grad
                    grads_arr = torch.stack(grads_arr)
                    n_obj, n_var = grads_arr.shape
                    if self.solver_name == 'epo':
                        epo_core = EPOCore(n_var, ray.unsqueeze(0))
                        alpha = epo_core.get_alpha(Jacobian=grads_arr, losses = loss_vec, idx=0)
                    else:
                        pmgda_core = PMGDACore(n_var, ray.unsqueeze(0))
                        alpha = pmgda_core.get_alpha(Jacobian=grads_arr, losses = loss_vec, idx=0)
                    loss = alpha @ loss_vec
                else:
                    assert False, 'Unknown solver_name'
                loss_batch.append(loss.cpu().detach().numpy() )
                loss.backward()
                self.optimizer.step()
            loss_epoch.append( np.mean(np.array(loss_batch)) )
        res = {'train_loss': loss_epoch}
        return res

    def eval(self, n_eval):
        """Mean test loss per preference, weighted by sample count.

        Evaluation disables autograd and restores both modules' prior modes.
        Training losses remain available separately from ``solve()``.
        """
        if not isinstance(n_eval, int) or n_eval <= 0:
            raise ValueError('n_eval must be a positive integer')
        uniform_prefs = torch.as_tensor(get_prefs(n_eval)).to(self.device)
        loss_pref = []
        previous_modes = self.hnet.training, self.net.training
        self.hnet.eval()
        self.net.eval()
        try:
            with torch.no_grad():
                for pref in uniform_prefs:
                    weights = self.hnet(pref)
                    total = np.zeros(len(self.obj_arr), dtype=np.float64)
                    count = 0
                    for batch in self.test_loader:
                        batch = {key: value.to(self.device) for key, value in batch.items()}
                        outputs = self.net(batch['data'], weights)
                        loss_vec = torch.stack([obj(logits, **batch)
                                                for logits, obj in zip(outputs, self.obj_arr)])
                        size = len(batch['data'])
                        total += loss_vec.cpu().numpy() * size
                        count += size
                    if count == 0:
                        raise ValueError('Cannot evaluate an empty test loader')
                    loss_pref.append(total / count)
        finally:
            self.hnet.train(previous_modes[0])
            self.net.train(previous_modes[1])
        return {'eval_loss': np.array(loss_pref),
                'prefs': uniform_prefs.cpu().numpy()}


class GradBaseMTLSolver:
    def __init__(self, problem_name, batch_size, step_size, epoch, core_solver, prefs, *,
                 device='cpu', data_root=None, val_size=None, split_seed=42,
                 architecture=None, seed=None, evaluation_split='test'):
        """Train independent MTL models using the existing gradient cores.

        Image inputs can select an external data file/root, an explicit validation
        fraction (zero keeps the author's training split), and a named network.
        ``seed`` pairs model initialization and minibatch order across methods.
        Image evaluation and inference bundles are separate from training losses.
        ``evaluation_split='test'`` preserves the legacy default. Select ``val``
        for training-side validation or None to avoid loading any evaluation data.
        """
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1:
            raise ValueError('epoch must be a positive integer')
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        if not np.isfinite(step_size) or step_size <= 0:
            raise ValueError('step_size must be finite and positive')
        if len(prefs) == 0:
            raise ValueError('prefs must contain at least one model preference')
        self.step_size = step_size
        self.problem_name = problem_name
        self.epoch = epoch
        self.device = torch.device(device)
        print('epoch', self.epoch)

        self.n_prob = len(prefs)
        self.batch_size = batch_size
        self.settings = mtl_setting_dict[self.problem_name]
        self.prefs = prefs
        self.core_solver = core_solver
        image_problem = problem_name in ('mnist', 'fashion', 'fmnist')
        if evaluation_split not in (None, 'val', 'test'):
            raise ValueError('evaluation_split must be val, test or None')
        if not image_problem and evaluation_split != 'test':
            raise ValueError('evaluation_split here applies only to image datasets')
        self.evaluation_split = evaluation_split
        if not image_problem and (val_size is not None or split_seed != 42):
            raise ValueError('val_size and split_seed here apply only to image datasets')
        dataset_options = {}
        if data_root is not None:
            dataset_options['data_root'] = data_root
        if val_size is not None:
            dataset_options['val_size'] = val_size
        if split_seed != 42:
            dataset_options['split_seed'] = split_seed
        train_dataset = get_dataset(self.problem_name, type='train', **dataset_options)
        test_dataset = (get_dataset(self.problem_name, type=evaluation_split, **dataset_options)
                        if evaluation_split is not None else None)
        if len(train_dataset) == 0:
            raise ValueError('Cannot train on an empty dataset')
        self.dataset = train_dataset
        self.seed = seed
        self.train_generator = None
        if seed is not None:
            if not isinstance(seed, int) or isinstance(seed, bool):
                raise ValueError('seed must be an integer')
            torch.manual_seed(seed)
            self.train_generator = torch.Generator().manual_seed(seed)
        self.train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                                                   num_workers=0, generator=self.train_generator)
        self.test_loader = (torch.utils.data.DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False,
                                                       num_workers=0) if test_dataset is not None else None)
        self.obj_arr = from_name( self.settings['objectives'], self.dataset.task_names() )
        actual_dim = tuple(train_dataset[0]['data'].shape)
        model_options = {'dim': actual_dim}
        if architecture is not None:
            model_options['architecture'] = architecture
        self.model_arr = [model_from_dataset(self.problem_name, **model_options).to(self.device)
                          for _ in range(self.n_prob)]
        self.optimizer_arr = [ torch.optim.Adam(model.parameters(), lr=self.step_size)
                               for model in self.model_arr ]
        self.update_counter = 0
        self.epochs_completed = 0
        self.solver_name = core_solver.core_name
        self.is_agg = self.solver_name.startswith('Agg')
        self.agg_name = core_solver.agg_name if self.is_agg else None

    def solve(self):
        prefs = self.prefs
        n_prob = len(prefs)
        loss_history = []
        for epoch_idx in tqdm( range(self.epoch) ):
            loss_total = np.zeros((n_prob, len(self.obj_arr)), dtype=np.float64)
            sample_count = 0
            for batch_idx, batch in enumerate(self.train_loader):
                # Step 1, get Jacobian_array and fs.
                loss_mat = [0] * n_prob
                Jacobian_array = [0] * n_prob
                for pref_idx, pref in enumerate(self.prefs):
                    model = self.model_arr[pref_idx]
                    model.train()
                    device = next(model.parameters()).device
                    model_batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                                   for key, value in batch.items()}
                    logits = model(model_batch['data'])
                    loss_vec = torch.stack(evaluate_mtl_objectives(logits, model_batch, self.obj_arr))
                    loss_mat[pref_idx] = loss_vec
                    if not self.is_agg:
                        Jacobian_ = calc_gradients_mtl(
                            model_batch['data'], model_batch, model, self.obj_arr, losses=loss_vec,
                            include_private=self.core_solver.core_name == 'MOOSVGDCore')
                        Jacobian = torch.stack([flatten_grads(elem) for elem in Jacobian_])
                        Jacobian_array[pref_idx] = Jacobian
                if not self.is_agg:
                    Jacobian_array = torch.stack(Jacobian_array)

                loss_mat = torch.stack(loss_mat)
                loss_mat_detach = loss_mat.detach()
                loss_mat_np = loss_mat.detach().cpu().numpy()
                # shape: (n_prob, n_obj)
                size = len(batch['data'])
                loss_total += loss_mat_np * size
                sample_count += size
                for idx in range(n_prob):
                    self.optimizer_arr[idx].zero_grad()
                # Step 2, get alpha_array
                if self.is_agg:
                    agg_func = get_agg_func(self.agg_name)
                    agg_val = agg_func(loss_mat, torch.as_tensor(prefs).to(loss_mat))
                    torch.sum(agg_val).backward()
                elif self.core_solver.core_name == 'MOOSVGDCore':
                    # Each particle owns an independent network. Transport full
                    # parameter gradients instead of mixing objective weights.
                    parameters = [[p for p in model.parameters() if p.requires_grad]
                                  for model in self.model_arr]
                    positions = torch.stack([torch.cat([p.detach().reshape(-1) for p in group])
                                             for group in parameters])
                    directions = self.core_solver.get_gradient(Jacobian_array, positions, loss_mat_detach)
                    for group, direction in zip(parameters, directions):
                        offset = 0
                        for parameter in group:
                            size = parameter.numel()
                            parameter.grad = direction[offset:offset + size].reshape_as(parameter).clone()
                            offset += size
                else:
                    if self.core_solver.core_name in ['EPOCore', 'MGDAUBCore', 'PMGDACore', 'RandomCore']:
                        alpha_array = torch.stack(
                            [self.core_solver.get_alpha(Jacobian_array[idx], loss_mat_detach[idx], idx) for idx in
                             range(self.n_prob)])
                    elif self.core_solver.core_name in ['PMTLCore', 'MOOSVGDCore', 'GradHVCore']:
                        if self.core_solver.core_name == 'GradHVCore':
                            alpha_array = self.core_solver.get_alpha_array(loss_mat_detach)
                        elif self.core_solver.core_name == 'PMTLCore':
                            alpha_array = self.core_solver.get_alpha_array(Jacobian_array, loss_mat_np, epoch_idx)
                        elif self.core_solver.core_name == 'MOOSVGDCore':
                            alpha_array = self.core_solver.get_alpha_array(Jacobian_array, loss_mat_detach)
                        else:
                            assert False, 'Unknown core_name'
                    else:
                        assert False, 'Unknown core_name'
                    alpha_array = torch.as_tensor(alpha_array).detach().to(loss_mat)
                    torch.sum(alpha_array * loss_mat).backward()
                for idx in range(n_prob):
                    self.optimizer_arr[idx].step()
                self.update_counter = getattr(self, 'update_counter', 0) + 1
            if sample_count == 0:
                raise ValueError('Cannot train on an empty loader')
            loss_history.append(loss_total / sample_count)
            self.epochs_completed = getattr(self, 'epochs_completed', 0) + 1
        res = {'loss_history': loss_history,
               'loss': loss_history[-1],
               'updates': self.update_counter,
               'epochs_completed': self.epochs_completed}
        return res

    def evaluate(self, loader=None):
        """Evaluate the two image tasks without using training losses or selecting a model."""
        if self.problem_name not in ('mnist', 'fashion', 'fmnist'):
            raise ValueError('This evaluator supports the two-task MultiMNIST image datasets')
        from libmoon.model.multimnist_predictor import evaluate_multimnist
        if loader is None:
            loader = self.test_loader
        if loader is None:
            raise ValueError('Supply an explicit evaluation loader or evaluation_split')
        return {'models': [evaluate_multimnist(model, loader) for model in self.model_arr],
                'prefs': torch.as_tensor(self.prefs).detach().cpu().tolist()}

    def save_model(self, path, model_index=0, *, metadata=None):
        """Save a portable image inference bundle; no training-resume state is included."""
        if self.problem_name not in ('mnist', 'fashion', 'fmnist'):
            raise ValueError('Image bundles support the MultiMNIST image datasets')
        if (not isinstance(model_index, int) or isinstance(model_index, bool)
                or not 0 <= model_index < len(self.model_arr)):
            raise ValueError('model_index must identify a trained model')
        from libmoon.model.multimnist_predictor import save_multimnist_bundle
        identity = ('shared_parameter_mgda_legacy' if self.solver_name == 'MGDAUBCore'
                    else 'ls' if self.is_agg and self.agg_name == 'ls' else self.solver_name)
        details = dict(metadata or {})
        details['method_identity'] = identity
        details['preference'] = torch.as_tensor(self.prefs[model_index]).detach().cpu().tolist()
        details['evaluation_split'] = self.evaluation_split
        details['training'] = {'epochs_completed': self.epochs_completed,
                               'updates': self.update_counter, 'seed': self.seed,
                               'optimizer': 'Adam', 'learning_rate': self.step_size}
        return save_multimnist_bundle(self.model_arr[model_index], path, metadata=details)

if __name__ == '__main__':
    print()
