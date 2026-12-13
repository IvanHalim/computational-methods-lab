"""Readable small-data estimators with NumPy arrays and numeric target labels."""

import numpy as np
from scipy.special import expit, logsumexp
from ._validation import array, xy, fitted, integer, positive
from .optimization import minimize
from .numerics import binary_logit_loss_gradient


class Standardizer:
    """Learn feature means/scales on training data; constant columns map to zero."""

    def fit(self, X):
        X = array(X, 2)
        self.n_features_in_ = X.shape[1]
        self.mean_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        return (fitted(self, X) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LinearRegression:
    """Least squares/ridge via an augmented least-squares solve; intercept unpenalized.

    Objective: ||y-Xw-b||^2 + alpha*||w||^2. Uses NumPy's SVD-based lstsq.
    """

    def __init__(self, alpha=0.0):
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        self.alpha = alpha

    def fit(self, X, y):
        X, y = xy(X, y)
        self.n_features_in_ = X.shape[1]
        design = np.column_stack([np.ones(len(X)), X])
        penalty = np.sqrt(self.alpha) * np.eye(design.shape[1])
        penalty[0, 0] = 0
        self.weights_ = np.linalg.lstsq(
            np.vstack([design, penalty]), np.r_[y, np.zeros(len(penalty))], rcond=None
        )[0]
        return self

    def predict(self, X):
        X = fitted(self, X)
        return self.weights_[0] + X @ self.weights_[1:]


def logistic_loss_gradient(weights, X, y, alpha=0.0):
    """Mean binary cross-entropy plus alpha/2 times squared non-intercept weights.

    X is the design matrix with a leading column of ones. Stable softplus loss.
    """
    z = X @ weights
    penalty = weights.copy()
    penalty[0] = 0
    cross_entropy, dz = binary_logit_loss_gradient(z, y)
    loss = cross_entropy + alpha / 2 * (penalty @ penalty)
    gradient = X.T @ dz + alpha * penalty
    return float(loss), gradient


class LogisticRegression:
    """Binary labels 0/1; Armijo optimization of a stable, consistently scaled loss."""

    def __init__(self, alpha=0.01, max_iter=2000, tol=1e-7):
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be nonnegative")
        integer(max_iter, "max_iter")
        positive(tol, "tol")
        self.alpha, self.max_iter, self.tol = alpha, max_iter, tol

    def fit(self, X, y):
        X, y = xy(X, y)
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("training requires both binary classes 0 and 1")
        self.n_features_in_ = X.shape[1]
        design = np.column_stack([np.ones(len(X)), X])

        def lossgrad(w):
            return logistic_loss_gradient(w, design, y, self.alpha)

        self.result_ = minimize(
            lambda w: lossgrad(w)[0],
            lambda w: lossgrad(w)[1],
            np.zeros(design.shape[1]),
            max_iter=self.max_iter,
            tol=self.tol,
        )
        self.weights_ = self.result_.x
        return self

    def predict_proba(self, X):
        X = fitted(self, X)
        p = expit(self.weights_[0] + X @ self.weights_[1:])
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class KNNClassifier:
    """Euclidean kNN; equal votes, deterministic smallest-label tie resolution."""

    def __init__(self, k=5):
        integer(k, "k")
        self.k = k

    def fit(self, X, y):
        X, y = xy(X, y)
        if self.k > len(X):
            raise ValueError("k exceeds training sample count")
        self.X_, self.y_ = X.copy(), y.copy()
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        X = fitted(self, X)
        d2 = ((X[:, None] - self.X_[None]) ** 2).sum(axis=2)
        neighbors = np.argsort(d2, axis=1, kind="stable")[:, : self.k]
        return np.column_stack([(self.y_[neighbors] == c).mean(axis=1) for c in self.classes_])

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class GaussianNB:
    """Independent Gaussian features with empirical class priors and variance floor."""

    def __init__(self, variance_floor=1e-9):
        positive(variance_floor, "variance_floor")
        self.variance_floor = variance_floor

    def fit(self, X, y):
        X, y = xy(X, y)
        self.n_features_in_, self.classes_ = X.shape[1], np.unique(y)
        self.means_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.vars_ = np.array([X[y == c].var(axis=0) for c in self.classes_]) + self.variance_floor
        self.log_priors_ = np.log([(y == c).mean() for c in self.classes_])
        return self

    def predict_proba(self, X):
        X = fitted(self, X)
        logp = self.log_priors_ - 0.5 * np.sum(
            np.log(2 * np.pi * self.vars_)[None]
            + (X[:, None] - self.means_[None]) ** 2 / self.vars_[None],
            axis=2,
        )
        return np.exp(logp - logsumexp(logp, axis=1, keepdims=True))

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class DecisionTreeClassifier:
    """CART-style binary splits using sample-weighted Gini impurity; no pruning."""

    def __init__(self, max_depth=4, min_leaf=1):
        integer(max_depth, "max_depth", 0)
        integer(min_leaf, "min_leaf")
        self.max_depth, self.min_leaf = max_depth, min_leaf

    def fit(self, X, y):
        X, y = xy(X, y)
        self.n_features_in_, self.classes_ = X.shape[1], np.unique(y)

        def grow(A, target, depth):
            probs = np.array([(target == c).mean() for c in self.classes_])
            node = {"probabilities": probs}
            best = len(target) * (1 - probs @ probs)
            choice = None
            if depth >= self.max_depth:
                return node
            for feature in range(A.shape[1]):
                unique = np.unique(A[:, feature])
                for threshold in unique[:-1] + np.diff(unique) / 2:
                    left = A[:, feature] <= threshold
                    if min(left.sum(), (~left).sum()) < self.min_leaf:
                        continue
                    impurity = 0.0
                    for mask in [left, ~left]:
                        p = np.array([(target[mask] == c).mean() for c in self.classes_])
                        impurity += mask.sum() * (1 - p @ p)
                    if impurity < best - 1e-14:
                        best, choice = impurity, (feature, threshold, left)
            if choice is not None:
                feature, threshold, left = choice
                node.update(
                    feature=feature,
                    threshold=threshold,
                    left=grow(A[left], target[left], depth + 1),
                    right=grow(A[~left], target[~left], depth + 1),
                )
            return node

        self.tree_ = grow(X, y, 0)
        return self

    def predict_proba(self, X):
        X = fitted(self, X)
        probabilities = []
        for row in X:
            node = self.tree_
            while "feature" in node:
                node = node["left" if row[node["feature"]] <= node["threshold"] else "right"]
            probabilities.append(node["probabilities"])
        return np.array(probabilities)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class GradientBoostingRegressor:
    """Squared-error boosting with exhaustive regression stumps; small data only."""

    def __init__(self, n_estimators=50, learning_rate=0.1):
        integer(n_estimators, "n_estimators")
        positive(learning_rate, "learning_rate")
        self.n_estimators, self.learning_rate = n_estimators, learning_rate

    def fit(self, X, y):
        X, y = xy(X, y)
        self.n_features_in_, self.intercept_ = X.shape[1], y.mean()
        prediction = np.full(len(y), self.intercept_)
        self.stumps_, self.loss_history_ = [], [np.mean((y - prediction) ** 2)]
        for _ in range(self.n_estimators):
            residual = y - prediction
            best_loss, best = np.inf, None
            for j in range(X.shape[1]):
                values = np.unique(X[:, j])
                for threshold in values[:-1] + np.diff(values) / 2:
                    left = X[:, j] <= threshold
                    a, b = residual[left].mean(), residual[~left].mean()
                    update = np.where(left, a, b)
                    loss = np.sum((residual - update) ** 2)
                    if loss < best_loss:
                        best_loss, best = loss, (j, threshold, a, b)
            if best is None:
                break
            self.stumps_.append(best)
            j, threshold, a, b = best
            prediction += self.learning_rate * np.where(X[:, j] <= threshold, a, b)
            self.loss_history_.append(np.mean((y - prediction) ** 2))
        self.loss_history_ = np.array(self.loss_history_)
        return self

    def predict(self, X):
        X = fitted(self, X)
        prediction = np.full(len(X), self.intercept_)
        for j, threshold, a, b in self.stumps_:
            prediction += self.learning_rate * np.where(X[:, j] <= threshold, a, b)
        return prediction
