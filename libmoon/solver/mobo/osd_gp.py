"""Independent exact Matérn-5/2 GPs for MOBO-OSD, in minimization coordinates."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


class Matern52:
    """Constant mean, ARD length scales, signal and observation variances.

    Match the parameter intervals of Ngo et al. Optimize positive parameters
    in log space. Input coordinates are in [0, 1], targets are standardized.
    """

    def __init__(self, x, y, maxiter):
        self.x = x
        d = x.shape[1]
        square = (x[:, None, :] - x[None, :, :]) ** 2
        eye = np.eye(len(x))

        def likelihood(theta):
            inv = np.exp(-2 * theta[:d])
            signal, noise = np.exp(theta[d:d + 2])
            radius = np.sqrt(5 * (square @ inv))
            scale = signal * np.exp(-radius)
            kernel = scale * (1 + radius + radius**2 / 3)
            factor = cho_factor(kernel + noise * eye)
            residual = y - theta[-1]
            weights = cho_solve(factor, residual)
            nll = np.log(np.diag(factor[0])).sum() + .5 * residual @ weights
            # d loss / d K, then contract with each kernel derivative.
            grad = .5 * (cho_solve(factor, eye) - np.outer(weights, weights))
            common = (5 / 3) * grad * scale * (1 + radius)
            lengths = np.einsum("ij,ijd->d", common, square) * inv
            return nll, np.r_[lengths, (grad * kernel).sum(), noise * grad.trace(), -weights.sum()]

        upper = .5 * np.log(1e3)
        fit = minimize(likelihood, np.r_[np.zeros(d + 1), np.log(1e-4), 0.],
                       jac=True, method="L-BFGS-B", options={"maxiter": maxiter},
                       bounds=[(-upper, upper)] * (d + 1) +
                       [(np.log(1e-6), np.log(1e-3)), (None, None)])
        if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
            raise FloatingPointError("Nonfinite MOBO-OSD GP fit")
        self.converged = bool(fit.success)
        self.inv = np.exp(-2 * fit.x[:d])
        self.signal, self.noise = np.exp(fit.x[d:d + 2])
        self.mean = fit.x[-1]
        self.factor = cho_factor(self._kernel(x) + self.noise * eye)
        self.weights = cho_solve(self.factor, y - self.mean)

    def _kernel(self, query, other=None):
        scale = np.sqrt(5 * self.inv)
        r = cdist(query * scale, (self.x if other is None else other) * scale)
        return self.signal * np.exp(-r) * (1 + r + r**2 / 3)

    def predict(self, query):
        return self.mean + self._kernel(query) @ self.weights

    def derivatives(self, point, *, hessian=False):
        """Posterior mean, latent std and their gradients, or the mean Hessian."""
        diff = point - self.x
        scaled = diff * self.inv
        radius = np.sqrt(5 * (diff * scaled).sum(axis=1))
        scale = self.signal * np.exp(-radius)
        slope = (-5 / 3) * scale * (1 + radius)
        if hessian:
            curve = (25 / 3) * scale * self.weights
            return (np.diag(self.inv * (slope @ self.weights)) +
                    (scaled.T * curve) @ scaled)
        kernel = scale * (1 + radius + radius**2 / 3)
        dk = slope[:, None] * scaled
        precision_k = cho_solve(self.factor, kernel, check_finite=False)
        variance = self.signal - kernel @ precision_k
        std = np.sqrt(max(variance, 1e-9))
        ds = -(precision_k @ dk) / std if variance > 1e-9 else np.zeros_like(point)
        return self.mean + kernel @ self.weights, std, self.weights @ dk, ds
