"""RBF kernels, kernel ridge regression, exact Gaussian processes, and acquisition."""

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.stats import norm
from ._validation import array, xy, fitted, positive


def rbf_kernel(X, Y, length_scale=1.0, variance=1.0):
    X, Y = array(X, 2), array(Y, 2)
    positive(length_scale, "length_scale")
    positive(variance, "variance")
    if X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must have the same feature count")
    d2 = ((X[:, None] - Y[None]) ** 2).sum(axis=2)
    return variance * np.exp(-0.5 * d2 / length_scale**2)


class GaussianProcess:
    """Zero-mean GP regression with a fixed RBF kernel and known noise variance.

    Dense O(n^3) training. Jitter is numerical regularization, not observation
    noise. predict returns latent covariance unless observation_noise=True.
    """

    def __init__(self, length_scale=1.0, variance=1.0, noise_variance=0.01, jitter=1e-10):
        positive(length_scale, "length_scale")
        positive(variance, "variance")
        positive(jitter, "jitter")
        if not np.isfinite(noise_variance) or noise_variance < 0:
            raise ValueError("noise_variance must be nonnegative")
        self.length_scale, self.variance = length_scale, variance
        self.noise_variance, self.jitter = noise_variance, jitter

    def _kernel(self, X, Y):
        return rbf_kernel(X, Y, self.length_scale, self.variance)

    def fit(self, X, y):
        X, y = xy(X, y)
        self.n_features_in_, self.X_ = X.shape[1], X.copy()
        K = self._kernel(X, X) + (self.noise_variance + self.jitter) * np.eye(len(X))
        self.L_ = np.linalg.cholesky(K)
        self.alpha_ = cho_solve((self.L_, True), y)
        self.log_marginal_likelihood_ = float(
            -0.5 * y @ self.alpha_ - np.log(np.diag(self.L_)).sum() - len(X) / 2 * np.log(2 * np.pi)
        )
        return self

    def predict(self, X, return_cov=False, observation_noise=False):
        X = fitted(self, X)
        cross = self._kernel(self.X_, X)
        mean = cross.T @ self.alpha_
        if not return_cov:
            return mean
        v = solve_triangular(self.L_, cross, lower=True)
        covariance = self._kernel(X, X) - v.T @ v
        covariance = (covariance + covariance.T) / 2
        if observation_noise:
            covariance += self.noise_variance * np.eye(len(X))
        return mean, covariance


class KernelRidge:
    """Dual kernel ridge solve with a fixed RBF kernel and no intercept."""

    def __init__(self, alpha=0.1, length_scale=1.0):
        positive(alpha, "alpha")
        positive(length_scale, "length_scale")
        self.alpha, self.length_scale = alpha, length_scale

    def fit(self, X, y):
        X, y = xy(X, y)
        self.n_features_in_, self.X_ = X.shape[1], X.copy()
        K = rbf_kernel(X, X, self.length_scale) + self.alpha * np.eye(len(X))
        self.dual_coef_ = np.linalg.solve(K, y)
        return self

    def predict(self, X):
        return rbf_kernel(fitted(self, X), self.X_, self.length_scale) @ self.dual_coef_


def expected_improvement(mean, std, incumbent, xi=0.0):
    """Expected improvement for MINIMIZATION, including zero-variance limits."""
    mean, std = array(mean), array(std)
    if (
        mean.shape != std.shape
        or (std < 0).any()
        or not np.isfinite([incumbent, xi]).all()
        or xi < 0
    ):
        raise ValueError("need matching mean/std, std>=0, finite incumbent, xi>=0")
    improvement = incumbent - mean - xi
    safe_std = np.where(std > 0, std, 1.0)
    z = improvement / safe_std
    return np.where(
        std > 0, improvement * norm.cdf(z) + std * norm.pdf(z), np.maximum(improvement, 0)
    )
