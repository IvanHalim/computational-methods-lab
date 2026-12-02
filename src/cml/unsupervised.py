"""PCA, Lloyd k-means, and a one-dimensional Gaussian mixture."""

import numpy as np
from scipy.special import logsumexp
from ._validation import array, fitted, integer, positive


class PCA:
    """Centered principal components using NumPy SVD; scaling is a separate choice."""

    def __init__(self, n_components=2):
        integer(n_components, "n_components")
        self.n_components = n_components

    def fit(self, X):
        X = array(X, 2)
        if len(X) < 2 or self.n_components > min(X.shape):
            raise ValueError("need >=2 observations and components <= min(X.shape)")
        self.n_features_in_, self.mean_ = X.shape[1], X.mean(axis=0)
        _, singular, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        variance = singular**2 / (len(X) - 1)
        self.components_, self.explained_variance_ = (
            vt[: self.n_components],
            variance[: self.n_components],
        )
        self.explained_variance_ratio_ = (
            self.explained_variance_ / variance.sum()
            if variance.sum()
            else np.zeros(self.n_components)
        )
        return self

    def transform(self, X):
        return (fitted(self, X) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        Z = array(Z, 2)
        if not hasattr(self, "components_") or Z.shape[1] != self.n_components:
            raise ValueError("fit first and supply the correct component count")
        return Z @ self.components_ + self.mean_


class KMeans:
    """Lloyd iterations with k-means++ seeds and multiple deterministic restarts."""

    def __init__(self, k=3, n_init=5, max_iter=100, tol=1e-6, seed=0):
        for name, value in [("k", k), ("n_init", n_init), ("max_iter", max_iter)]:
            integer(value, name)
        positive(tol, "tol")
        self.k, self.n_init, self.max_iter, self.tol, self.seed = k, n_init, max_iter, tol, seed

    def fit(self, X):
        X = array(X, 2)
        if len(np.unique(X, axis=0)) < self.k:
            raise ValueError("k exceeds distinct sample count")
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.seed)
        best = np.inf
        for _ in range(self.n_init):
            centers = [X[rng.integers(len(X))]]
            for _ in range(1, self.k):
                distances = ((X[:, None] - np.array(centers)[None]) ** 2).sum(axis=2).min(axis=1)
                centers.append(X[rng.choice(len(X), p=distances / distances.sum())])
            centers = np.array(centers)
            history, converged = [], False
            for iteration in range(self.max_iter):
                d2 = ((X[:, None] - centers[None]) ** 2).sum(axis=2)
                labels = d2.argmin(axis=1)
                history.append(float(d2[np.arange(len(X)), labels].sum()))
                updated = centers.copy()
                for j in range(self.k):
                    if np.any(labels == j):
                        updated[j] = X[labels == j].mean(axis=0)
                    # Empty clusters retain their old center, preserving monotonicity.
                if np.max(np.linalg.norm(updated - centers, axis=1)) <= self.tol:
                    centers, converged = updated, True
                    break
                centers = updated
            final_d2 = ((X[:, None] - centers[None]) ** 2).sum(axis=2)
            labels = final_d2.argmin(axis=1)
            inertia = float(final_d2[np.arange(len(X)), labels].sum())
            history.append(inertia)
            if inertia < best:
                best = inertia
                self.cluster_centers_, self.labels_, self.inertia_ = centers, labels, inertia
                self.history_, self.converged_, self.n_iter_ = (
                    np.array(history),
                    converged,
                    iteration + 1,
                )
        return self

    def predict(self, X):
        X = fitted(self, X)
        return ((X[:, None] - self.cluster_centers_[None]) ** 2).sum(axis=2).argmin(axis=1)


class GaussianMixture1D:
    """EM for a scalar Gaussian mixture; quantile initialization and variance floor."""

    def __init__(self, k=2, max_iter=200, tol=1e-7, variance_floor=1e-6):
        integer(k, "k")
        integer(max_iter, "max_iter")
        positive(tol, "tol")
        positive(variance_floor, "variance_floor")
        self.k, self.max_iter, self.tol, self.variance_floor = k, max_iter, tol, variance_floor

    def _log_joint(self, x):
        return np.log(self.weights_) - 0.5 * (
            np.log(2 * np.pi * self.variances_) + (x[:, None] - self.means_) ** 2 / self.variances_
        )

    def fit(self, x):
        x = array(x, 1)
        if len(x) < self.k:
            raise ValueError("k exceeds sample count")
        self.means_ = np.quantile(x, (np.arange(self.k) + 0.5) / self.k)
        self.variances_ = np.full(self.k, max(x.var(), self.variance_floor))
        self.weights_ = np.full(self.k, 1 / self.k)
        history = [float(logsumexp(self._log_joint(x), axis=1).sum())]
        self.converged_ = False
        for _ in range(self.max_iter):
            joint = self._log_joint(x)
            responsibilities = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
            counts = responsibilities.sum(axis=0)
            if np.any(counts < 1e-12):
                raise RuntimeError("mixture component collapsed; reduce k or rescale data")
            self.weights_ = counts / len(x)
            self.means_ = (responsibilities * x[:, None]).sum(axis=0) / counts
            self.variances_ = np.maximum(
                (responsibilities * (x[:, None] - self.means_) ** 2).sum(axis=0) / counts,
                self.variance_floor,
            )
            history.append(float(logsumexp(self._log_joint(x), axis=1).sum()))
            if abs(history[-1] - history[-2]) <= self.tol * (1 + abs(history[-2])):
                self.converged_ = True
                break
        self.log_likelihood_history_ = np.array(history)
        return self

    def predict_proba(self, x):
        if not hasattr(self, "weights_"):
            raise ValueError("fit must be called first")
        joint = self._log_joint(array(x, 1))
        return np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
