import matplotlib.pyplot as plt

from libmoon.problem.synthetic.mop import BaseMOP
import torch
import numpy as np
from torch import Tensor
from torch import nn

import argparse
from numbers import Integral
'''
    (1) Regression, adpats from: Hu et al. Revisiting Scalarization in Multi-Task Learning:
            A Theoretical Perspective. NeurIPS 2023.
'''


class VirationalInference():
    def __init__(self):
        pass

class MOOGaussian(BaseMOP):
    def __init__(self, n_var=1, n_obj=2):
        if isinstance(n_var, bool) or not isinstance(n_var, Integral) or n_var < 1 or n_obj != 2:
            raise ValueError('MOOGaussian requires positive dimension and two objectives')
        super().__init__(n_var=n_var, n_obj=n_obj, lbound=None, ubound=None)
        self.dist1 = torch.distributions.Normal(0, 1)
        self.dist2 = torch.distributions.Normal(1, 1)
        self.problem_name = 'moogaussian'

    def _evaluate_torch(self, x):
        n_prob = len(x)
        result_arr = []
        for idx in range(n_prob):
            dist = torch.distributions.Normal(x[idx], 1)
            kl1 = torch.distributions.kl.kl_divergence(self.dist1, dist)
            kl2 = torch.distributions.kl.kl_divergence(self.dist2, dist)
            # Independent coordinates form one multivariate distribution;
            # each objective is the sum of its coordinate-wise KL values.
            result_arr.append(torch.stack((kl1.sum(), kl2.sum())))
        res = torch.stack(result_arr)
        return res

    def _get_pf(self, n_points: int = 100):
        if isinstance(n_points, bool) or not isinstance(n_points, Integral) or n_points < 1:
            raise ValueError('n_points must be a positive integer')
        mu_arr = np.linspace(0, 1, n_points)
        return self.n_var * np.column_stack((mu_arr**2, (1 - mu_arr)**2)) / 2



class MODM(BaseMOP):
    def __init__(self, n_var=5, n_obj=2, mu1=None, Sigma1=None,
                         mu2=None, Sigma2=None):
        '''
            Description:
                MODM problem. KL divergence matching between two multi-variate Gaussian distributions.
        '''
        if isinstance(n_var, bool) or not isinstance(n_var, Integral) or n_var < 1 or n_obj != 2:
            raise ValueError('MODM requires positive dimension and two objectives')
        super().__init__(n_var=n_var, n_obj=n_obj)

        if mu1 is None:
            mu1 = torch.zeros(n_var)
            Sigma1 = torch.eye(n_var)
        if mu2 is None:
            mu2 = torch.ones(n_var)
            Sigma2 = torch.eye(n_var)
        self.mu1 = mu1
        self.Sigma1 = Sigma1
        self.mu2 = mu2
        self.Sigma2 = Sigma2
        self.dist1 = torch.distributions.MultivariateNormal(self.mu1, self.Sigma1)
        self.dist2 = torch.distributions.MultivariateNormal(self.mu2, self.Sigma2)
        self.problem_name = 'modm'

    def _evaluate_torch(self, x):
        '''
            Input: x: torch.Tensor, shape: (n_prob, n_var)
            Output: torch.Tensor, shape: (n_prob, n_obj)
        '''
        n_prob, n_var = x.shape
        Sigma = torch.eye(self.n_var, dtype=x.dtype, device=x.device)
        dist1 = torch.distributions.MultivariateNormal(self.mu1.to(x), self.Sigma1.to(x))
        dist2 = torch.distributions.MultivariateNormal(self.mu2.to(x), self.Sigma2.to(x))

        kl_arr = []
        for prob_idx in range(n_prob):
            x_i = x[prob_idx]
            dist = torch.distributions.MultivariateNormal(x_i, Sigma)
            kl1 = torch.distributions.kl.kl_divergence(dist, dist1)
            kl2 = torch.distributions.kl.kl_divergence(dist, dist2)
            kl_arr.append(torch.stack([kl1, kl2]))
        return torch.stack(kl_arr)


    def _get_pf(self, n_points: int = 100):
        if isinstance(n_points, bool) or not isinstance(n_points, Integral) or n_points < 1:
            raise ValueError('n_points must be a positive integer')
        # For q=N(x,I), each KL is a convex quadratic in x with Hessian
        # Sigma_i^{-1}. Solve each weighted objective, including nonuniform
        # means and unequal target covariances, instead of repeating mu[0].
        identity = torch.eye(self.n_var, dtype=self.mu1.dtype, device=self.mu1.device)
        p1 = torch.linalg.solve(self.Sigma1, identity)
        p2 = torch.linalg.solve(self.Sigma2.to(identity), identity)
        mu2 = self.mu2.to(self.mu1)
        solutions = []
        for t in torch.linspace(0, 1, n_points, dtype=identity.dtype, device=identity.device):
            precision = (1 - t) * p1 + t * p2
            rhs = (1 - t) * (p1 @ self.mu1) + t * (p2 @ mu2)
            solutions.append(torch.linalg.solve(precision, rhs))
        return self._evaluate_torch(torch.stack(solutions)).detach().cpu().numpy()



class MOOVAE:
    def __init__(self):
        pass

    def _evaluate_torch(self, x):
        pass


class LinearRegreesion(BaseMOP):
    def __init__(self, n_var=5, n_obj=2):
        lbound = np.zeros(n_var)
        ubound = np.ones(n_var)
        super().__init__(n_var=n_var,
                         n_obj=n_obj,
                         lbound=lbound,
                         ubound=ubound)
        # k : n_obj. k regression tasks.
        self.problem_name = 'regression'
        self.p = 5
        self.q = n_var // self.p
        self.n_var = n_var
        self.n = 40
        # self.k = n_obj
        rng = np.random.RandomState(0)
        self.X = Tensor(rng.rand(self.n, self.p))
        self.Y = Tensor(rng.rand(self.n, n_obj))

    def _evaluate_torch(self, W: torch.Tensor):
        # W.shape: (n_prob, p)
        W_ = W.reshape(-1, self.p, self.q)
        n_prob = W.shape[0]
        loss_prob = []
        for prob_idx in range(n_prob):
            W_idx = W_[prob_idx,:,:]
            Z = (self.X @ W_idx)
            # Work with the design directly to avoid squaring its condition
            # number. Compute all task residuals without a dense projector.
            coefficients = torch.linalg.pinv(Z) @ self.Y
            residuals = self.Y - Z @ coefficients
            loss_prob.append(residuals.square().sum(dim=0))
        loss_prob = torch.stack(loss_prob)
        return loss_prob
    def _evaluate_numpy(self, x: np.ndarray):
        pass


class NNRegression(nn.Module):
    '''
    '''
    def __init__(self, n_var=5, n_obj=2):
        super(NNRegression, self).__init__()
        lbound = np.zeros(n_var)
        ubound = np.ones(n_var)
        # k : n_obj. k (m) regression tasks.
        # n is the sample numble.
        # p is the input dimension.
        # q is the task specific layer.
        self.problem_name = 'regression_nn'
        self.p = 5
        self.q = 1
        self.n_var = n_var
        self.n = 40
        self.X = Tensor( np.random.rand(self.n, self.p) )
        self.backbone = nn.Sequential(
            nn.Linear(self.p, 60),
            nn.ReLU(),
            nn.Linear(60, 60),
            nn.ReLU(),
            nn.Linear(60, self.q)
        )
        self.task1 = nn.Sequential(
            nn.Linear(self.q, 60),
            nn.ReLU(),
            nn.Linear(60, 1)
        )
        self.task2 = nn.Sequential(
            nn.Linear(self.q, 60),
            nn.ReLU(),
            nn.Linear(60, 1)
        )

    def generate_data(self):
        mid = self.backbone(self.X)
        self.Y1 = self.task1(mid)
        self.Y2 = self.task2(mid)
        self.Y = torch.cat((self.Y1, self.Y2), dim=1)
        return self.X, self.Y


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='example script')
    parser.add_argument('--n-var', type=int, default=5)
    parser.add_argument('--n-prob', type=int, default=10)
    problem = MOOVAE()
    obj = problem.evaluate(torch.rand(10, 5))
