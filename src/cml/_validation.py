"""Small shared validation helpers; public algorithms document narrower assumptions."""

import numpy as np


def array(x, ndim=None, name="array"):
    x = np.asarray(x, dtype=float)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be nonempty and finite")
    if ndim is not None and x.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    return x


def positive(value, name="value"):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def integer(value, name="value", minimum=1):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")


def xy(X, y):
    X, y = array(X, 2, "X"), array(y, 1, "y")
    if len(X) != len(y):
        raise ValueError("X and y must have equal sample counts")
    return X, y


def fitted(model, X):
    if not hasattr(model, "n_features_in_"):
        raise ValueError("fit must be called before prediction")
    X = array(X, 2, "X")
    if X.shape[1] != model.n_features_in_:
        raise ValueError("feature count differs from training data")
    return X
