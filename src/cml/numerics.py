"""Floating-point arithmetic, conditioning, and finite-difference checks."""

import numpy as np
from scipy.special import expit
from ._validation import array, positive


def kahan_sum(values):
    """Compensated summation; reduces (but does not eliminate) rounding error."""
    values = array(values, 1)
    total, correction = 0.0, 0.0
    for value in values:
        adjusted = value - correction
        updated = total + adjusted
        correction = (updated - total) - adjusted
        total = updated
    return float(total)


def quadratic_roots(a, b, c):
    """Real roots using a cancellation-resistant formula; nonzero quadratic term."""
    a, b, c = array([a, b, c], 1)
    if a == 0:
        raise ValueError("a must be nonzero")
    # Scaling avoids overflow in b*b for large finite coefficients.
    scale = max(abs(a), abs(b), abs(c))
    a, b, c = a / scale, b / scale, c / scale
    disc = b * b - 4 * a * c
    if disc < 0:
        raise ValueError("only real roots are supported")
    q = -0.5 * (b + np.copysign(np.sqrt(disc), b))
    if q == 0:
        return np.array([0.0, 0.0])
    return np.sort([q / a, c / q])


def finite_gradient(f, x, h=1e-5):
    """Central differences with a relative per-coordinate step."""
    x = array(x, 1).copy()
    positive(h, "h")
    g = np.empty_like(x)
    for i in range(len(x)):
        step = h * max(1.0, abs(x[i]))
        delta = np.zeros_like(x)
        delta[i] = step
        g[i] = (f(x + delta) - f(x - delta)) / (2 * step)
    return g


def relative_error(estimate, reference):
    """Normwise error, using an absolute error when the reference is zero."""
    estimate, reference = array(estimate), array(reference)
    if estimate.shape != reference.shape:
        raise ValueError("shapes must match")
    norm = np.linalg.norm(reference)
    return float(np.linalg.norm(estimate - reference) / (norm if norm else 1.0))


def binary_logit_loss_gradient(logits, targets):
    """Mean Bernoulli cross-entropy and derivative with respect to each logit.

    Evaluate each class's tail directly. At z=40, sigmoid(z) can round to
    one even though the positive-class loss and derivative are representable.
    """
    z, y = np.asarray(logits, float), np.asarray(targets, float)
    if z.ndim != 1 or z.size == 0 or y.shape != z.shape:
        raise ValueError("logits and targets must be matching nonempty vectors")
    if not np.isfinite(z).all() or not np.all((0 <= y) & (y <= 1)):
        raise ValueError("need finite logits and targets in [0,1]")
    loss = y * np.logaddexp(0.0, -z) + (1 - y) * np.logaddexp(0.0, z)
    derivative = ((1 - y) * expit(z) - y * expit(-z)) / len(y)
    return float(loss.mean()), derivative
