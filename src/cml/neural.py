"""Scalar reverse-mode autodiff and a vectorized one-hidden-layer binary MLP."""

import numpy as np
from scipy.special import expit
from ._validation import xy, fitted, integer, positive
from .numerics import binary_logit_loss_gradient


class Value:
    """A scalar computation graph. backward() resets reachable gradients each call.

    Supported operations: +, -, *, /, constant powers, tanh, exp, log.
    This is a small instructional engine; no tensor broadcasting or higher derivatives.
    """

    def __init__(self, data, parents=()):
        self.data, self.grad = float(data), 0.0
        self.parents = tuple(parents)
        self._backward = lambda: None

    @staticmethod
    def _value(other):
        return other if isinstance(other, Value) else Value(other)

    def __add__(self, other):
        other = self._value(other)
        out = Value(self.data + other.data, (self, other))

        def backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = backward
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = self._value(other)
        out = Value(self.data * other.data, (self, other))

        def backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = backward
        return out

    __rmul__ = __mul__

    def __pow__(self, power):
        if not isinstance(power, (int, float)):
            raise TypeError("only constant real powers are supported")
        if self.data < 0 and not float(power).is_integer():
            raise ValueError("fractional powers require a nonnegative base")
        out = Value(self.data**power, (self,))

        def backward():
            self.grad += (0.0 if power == 0 else power * self.data ** (power - 1)) * out.grad

        out._backward = backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -self._value(other)

    def __rsub__(self, other):
        return self._value(other) + -self

    def __truediv__(self, other):
        return self * self._value(other) ** -1

    def __rtruediv__(self, other):
        return self._value(other) * self**-1

    def tanh(self):
        t = np.tanh(self.data)
        out = Value(t, (self,))
        out._backward = lambda: self._accumulate((1 - t * t) * out.grad)
        return out

    def exp(self):
        out = Value(np.exp(self.data), (self,))
        out._backward = lambda: self._accumulate(out.data * out.grad)
        return out

    def log(self):
        if self.data <= 0:
            raise ValueError("log requires positive input")
        out = Value(np.log(self.data), (self,))
        out._backward = lambda: self._accumulate(out.grad / self.data)
        return out

    def _accumulate(self, grad):
        self.grad += grad

    def backward(self):
        # Iterative postorder traversal avoids a Python recursion-depth limit.
        order, visited, stack = [], set(), [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent in node.parents)
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            node._backward()


def mlp_loss_gradient(parameters, X, y):
    """Binary cross-entropy and analytic gradients for tanh hidden units."""
    X = np.asarray(X, dtype=float)
    W1, b1, W2, b2 = (np.asarray(p, dtype=float) for p in parameters)
    if (
        X.ndim != 2
        or W1.ndim != 2
        or W1.shape[0] != X.shape[1]
        or b1.shape != (W1.shape[1],)
        or W2.shape != b1.shape
        or b2.shape not in {(), (1,)}
    ):
        raise ValueError("expected X(n,d), W1(d,h), b1(h), W2(h), scalar or length-one b2")
    hidden = np.tanh(X @ W1 + b1)
    logits = hidden @ W2 + b2
    loss, dz = binary_logit_loss_gradient(logits, y)
    dW2, db2 = hidden.T @ dz, np.sum(dz)
    dh = dz[:, None] * W2[None] * (1 - hidden**2)
    return float(loss), (X.T @ dh, dh.sum(axis=0), dW2, np.asarray(db2).reshape(b2.shape))


class MLPClassifier:
    """Full-batch gradient descent, one tanh hidden layer, binary labels 0/1."""

    def __init__(self, hidden=12, learning_rate=0.1, steps=2000, seed=0):
        integer(hidden, "hidden")
        integer(steps, "steps")
        positive(learning_rate, "learning_rate")
        self.hidden, self.learning_rate, self.steps, self.seed = hidden, learning_rate, steps, seed

    def fit(self, X, y):
        X, y = xy(X, y)
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("requires both classes 0 and 1")
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.seed)
        self.parameters_ = (
            rng.normal(size=(X.shape[1], self.hidden)) / np.sqrt(X.shape[1]),
            np.zeros(self.hidden),
            rng.normal(size=self.hidden) / np.sqrt(self.hidden),
            np.array(0.0),
        )
        history = []
        for _ in range(self.steps):
            loss, gradients = mlp_loss_gradient(self.parameters_, X, y)
            if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in gradients):
                raise FloatingPointError("MLP training diverged")
            history.append(loss)
            self.parameters_ = tuple(
                p - self.learning_rate * g for p, g in zip(self.parameters_, gradients)
            )
        history.append(mlp_loss_gradient(self.parameters_, X, y)[0])
        self.loss_history_ = np.array(history)
        return self

    def predict_proba(self, X):
        X = fitted(self, X)
        W1, b1, W2, b2 = self.parameters_
        p = expit(np.tanh(X @ W1 + b1) @ W2 + b2)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
