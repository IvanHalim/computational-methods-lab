"""Small unconstrained and box-constrained first/second order optimizers."""

from dataclasses import dataclass
import numpy as np
from ._validation import array, integer, positive


@dataclass
class OptimizeResult:
    x: np.ndarray
    fun: float
    history: np.ndarray
    converged: bool
    iterations: int
    reason: str


def minimize(
    f,
    grad,
    x0,
    method="gradient",
    hess=None,
    learning_rate=1.0,
    tol=1e-8,
    max_iter=2000,
    bounds=None,
):
    """Armijo descent using gradient, Newton, or projected gradient steps.

    Newton uses a Hessian direction when descending, otherwise steepest descent.
    For bounds, stationarity uses the unit-step projected-gradient mapping.
    Only box constraints are supported. History includes the initial objective.
    """
    x = array(x0, 1).copy()
    positive(learning_rate, "learning_rate")
    positive(tol, "tol")
    integer(max_iter, "max_iter")
    if method not in {"gradient", "newton"}:
        raise ValueError("method must be gradient or newton")
    if method == "newton" and (hess is None or bounds is not None):
        raise ValueError("Newton requires hess and does not support bounds")
    lower, upper = np.full_like(x, -np.inf), np.full_like(x, np.inf)
    if bounds is not None:
        box = np.asarray(bounds, dtype=float)
        if box.shape != (len(x), 2) or np.isnan(box).any() or (box[:, 0] > box[:, 1]).any():
            raise ValueError("bounds must have shape (n,2) and lower <= upper")
        lower, upper = box.T
        x = np.clip(x, lower, upper)
    value = float(f(x))
    if not np.isfinite(value):
        raise ValueError("initial objective must be finite")
    history = [value]
    reason, converged = "iteration limit", False
    for _ in range(max_iter):
        g = array(grad(x), 1, "gradient")
        if g.shape != x.shape:
            raise ValueError("gradient must match x")
        # Algebraically x - clip(x - g, lower, upper). This form preserves
        # small interior gradients when x is too large to represent x - g.
        mapping = np.clip(g, x - upper, x - lower)
        if np.linalg.norm(mapping, np.inf) <= tol:
            reason, converged = "stationarity tolerance", True
            break
        direction = -g
        if method == "newton":
            H = array(hess(x), 2, "Hessian")
            if H.shape != (len(x), len(x)):
                raise ValueError("Hessian must have shape (n,n)")
            try:
                candidate = np.linalg.solve(H, -g)
                if g @ candidate < 0:
                    direction = candidate
            except np.linalg.LinAlgError:
                pass  # A singular Hessian uses the documented gradient fallback.
        step, accepted = learning_rate, False
        for _ in range(60):
            trial = np.clip(x + step * direction, lower, upper)
            trial_value = float(f(trial))
            if np.isfinite(trial_value) and trial_value <= value + 1e-4 * (g @ (trial - x)):
                accepted = True
                break
            step *= 0.5
        if not accepted or np.array_equal(trial, x):
            reason = "line search stalled"
            break
        x, value = trial, trial_value
        history.append(value)
    if not converged:
        g = array(grad(x), 1)
        if np.linalg.norm(np.clip(g, x - upper, x - lower), np.inf) <= tol:
            reason, converged = "stationarity tolerance", True
    return OptimizeResult(x, value, np.array(history), converged, len(history) - 1, reason)


def momentum_descent(f, grad, x0, learning_rate=0.01, momentum=0.9, steps=200):
    """Fixed-budget heavy-ball experiment; no convergence guarantee or line search."""
    x = array(x0, 1).copy()
    positive(learning_rate, "learning_rate")
    integer(steps, "steps")
    if not 0 <= momentum < 1:
        raise ValueError("momentum must lie in [0,1)")
    v, history = np.zeros_like(x), [float(f(x))]
    for _ in range(steps):
        g = array(grad(x), 1)
        if g.shape != x.shape:
            raise ValueError("gradient shape must match x")
        v = momentum * v - learning_rate * g
        x += v
        value = float(f(x))
        if not np.isfinite(value):
            raise FloatingPointError("momentum iteration diverged")
        history.append(value)
    return OptimizeResult(x, history[-1], np.array(history), False, steps, "fixed budget")
