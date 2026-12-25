import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, ConstantKernel
from sklearn.utils.optimize import _check_optimize_result
from scipy.optimize import minimize
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist

from libmoon.solver.mobo.surrogate_models.base import SurrogateModel
 


class GaussianProcess(SurrogateModel):
    '''
    Gaussian process
    '''
    def __init__(self, n_var, n_obj, nu=5, **kwargs):
        super().__init__(n_var, n_obj)
        
        if nu not in (1, 3, 5) and nu > 0:
            raise ValueError("Supported nu values are 1, 3, 5 or <=0 for RBF")
        self.nu = nu
        self.gps = []

        def constrained_optimization(obj_func, initial_theta, bounds):
            opt_res = minimize(obj_func, initial_theta, method="L-BFGS-B", jac=True, bounds=bounds)
            _check_optimize_result("lbfgs", opt_res)
            # Rank failed searches using the likelihood of the returned parameters.
            loss = opt_res.fun if opt_res.success else obj_func(opt_res.x, eval_gradient=False)
            return opt_res.x, loss

        for _ in range(n_obj):
            if nu > 0:
                main_kernel = Matern(length_scale=np.ones(n_var), length_scale_bounds=(np.sqrt(1e-3), np.sqrt(1e3)), nu=0.5 * nu)
            else:
                main_kernel = RBF(length_scale=np.ones(n_var), length_scale_bounds=(np.sqrt(1e-3), np.sqrt(1e3)))
            
            kernel = ConstantKernel(constant_value=1.0, constant_value_bounds=(np.sqrt(1e-3), np.sqrt(1e3))) * \
                main_kernel + \
                ConstantKernel(constant_value=1e-2, constant_value_bounds=(np.exp(-6), np.exp(0)))
            
            gp = GaussianProcessRegressor(kernel=kernel, optimizer=constrained_optimization)
            self.gps.append(gp)

    def fit(self, X, Y):
        X, Y = np.asarray(X), np.asarray(Y)
        # Repeated deterministic observations make K nearly singular. For a
        # group of k identical (X, Y) rows, retaining one row with alpha/k is
        # the same Gaussian likelihood up to a theta-independent constant.
        # Keep the external observation history and its query count unchanged.
        grouped = None
        if X.ndim == 2 and Y.ndim == 2 and len(X) == len(Y) and len(X):
            _, first, inverse, counts = np.unique(
                X, axis=0, return_index=True, return_inverse=True, return_counts=True
            )
            if len(first) < len(X) and np.array_equal(Y, Y[first[inverse]]):
                order = np.argsort(first)
                grouped = (first[order], counts[order])

        for i, gp in enumerate(self.gps):
            # Restore the caller's scalar alpha when the same GP is refit.
            previous = getattr(gp, "_libmoon_effective_alpha", None)
            if previous is not None and np.array_equal(gp.alpha, previous):
                alpha = gp._libmoon_original_alpha
            else:
                alpha = gp.alpha
            if grouped is not None and np.isscalar(alpha) and alpha > 0 and not gp.normalize_y:
                indices, counts = grouped
                gp._libmoon_original_alpha = alpha
                gp.alpha = alpha / counts
                gp._libmoon_effective_alpha = gp.alpha.copy()
                gp.fit(X[indices], Y[indices, i])
            else:
                gp.alpha = alpha
                gp._libmoon_effective_alpha = None
                gp.fit(X, Y[:, i])
        
    def evaluate(self, X, cal_std: bool = True, cal_grad: bool=False, calc_hessian=False):
        if calc_hessian:
            raise NotImplementedError("GP Hessians are not validated; use first derivatives")
        F, dF = [], [] # mean
        S, dS = [], [] # std

        for gp in self.gps:

            # mean
            K = gp.kernel_(X, gp.X_train_) # K: shape (N, N_train)
            y_mean = K.dot(gp.alpha_)
            
            F.append(y_mean) # y_mean: shape (N,)

            if cal_std:
                
                # Avoid explicitly forming K^-1: repeated or nearby inputs can
                # make the covariance ill-conditioned and amplify cancellation.
                # K_train = L L^T, so k K_train^-1 k^T = ||L^-1 k^T||^2.
                v = solve_triangular(gp.L_, K.T, lower=True)
                y_var = gp.kernel_.diag(X) - np.einsum("ij,ij->j", v, v)

                y_var_negative = y_var < 0
                if np.any(y_var_negative):
                    y_var[y_var_negative] = 0.0

                y_std = np.sqrt(y_var)

                S.append(y_std) # y_std: shape (N,)

            if not cal_grad:
                continue

            ell = np.exp(gp.kernel_.theta[1:-1]) # ell: shape (n_var,)
            sf2 = np.exp(gp.kernel_.theta[0]) # sf2: shape (1,)
            d = np.expand_dims(cdist(X / ell, gp.X_train_ / ell), 2) # d: shape (N, N_train, 1)
            X_, X_train_ = np.expand_dims(X, 1), np.expand_dims(gp.X_train_, 0)
            dd_N = X_ - X_train_ # numerator
            dd_D = d * ell ** 2 # denominator
            dd = safe_divide(dd_N, dd_D) # dd: shape (N, N_train, n_var)

            if self.nu == 1:
                dK = -sf2 * np.exp(-d) * dd

            elif self.nu == 3:
                dK = -3 * sf2 * np.exp(-np.sqrt(3) * d) * d * dd

            elif self.nu == 5:
                dK = -5. / 3 * sf2 * np.exp(-np.sqrt(5) * d) * (1 + np.sqrt(5) * d) * d * dd

            else: # RBF
                dK = -sf2 * np.exp(-0.5 * d ** 2) * d * dd

            dK_T = dK.transpose(0, 2, 1) # dK: shape (N, N_train, n_var), dK_T: shape (N, n_var, N_train)

            dy_mean = dK_T @ gp.alpha_ # gp.alpha_: shape (N_train,)
            dF.append(dy_mean) # dy_mean: shape (N, n_var)

            if cal_std:
                # Differentiate the triangular solve, using the same L as
                # the variance calculation and no explicit inverse.
                n_train = gp.L_.shape[0]
                dv = solve_triangular(
                    gp.L_, dK_T.reshape(-1, n_train).T, lower=True
                ).reshape(n_train, X.shape[0], -1)
                dy_var = -2 * np.einsum("in,ink->nk", v, dv)
                dy_std = 0.5 * safe_divide(dy_var, y_std[:, None])
                dS.append(dy_std)

        F = np.stack(F, axis=1)
        dF = np.stack(dF, axis=1) if cal_grad else None

        S = np.stack(S, axis=1) if cal_std else None
        dS = np.stack(dS, axis=1) if cal_std and cal_grad else None

        out = {'F': F, 'dF': dF, 'hF': None, 'S': S, 'dS': dS, 'hS': None}
        return out

def safe_divide(x1, x2):
    '''
    Divide x1 / x2, return 0 where x2 == 0
    '''
    return np.divide(x1, x2, out=np.zeros(np.broadcast(x1, x2).shape), where=(x2 != 0))
