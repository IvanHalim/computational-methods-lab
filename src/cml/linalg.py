"""Dense educational linear algebra; NumPy/SciPy remain production references."""

from dataclasses import dataclass
import numpy as np
from ._validation import array, integer, positive


def _system(A, b):
    A, b = array(A, 2, "A"), array(b, 1, "b")
    if A.shape != (len(b), len(b)):
        raise ValueError("A must be square and match b")
    return A, b


def gaussian_elimination(A, b):
    """Solve Ax=b with partial pivoting; O(n^3) time and O(n^2) storage."""
    A, b = _system(A, b)
    A, b = A.copy(), b.copy()
    n = len(b)
    tolerance = np.finfo(float).eps * n * np.linalg.norm(A, np.inf)
    for k in range(n):
        pivot = k + np.argmax(abs(A[k:, k]))
        if abs(A[pivot, k]) <= tolerance:
            raise np.linalg.LinAlgError("singular or numerically singular system")
        A[[k, pivot]], b[[k, pivot]] = A[[pivot, k]], b[[pivot, k]]
        for i in range(k + 1, n):
            ratio = A[i, k] / A[k, k]
            A[i, k:] -= ratio * A[k, k:]
            b[i] -= ratio * b[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1 :] @ x[i + 1 :]) / A[i, i]
    return x


def modified_gram_schmidt(A):
    """Thin QR for full-column-rank matrices (one pass, no reorthogonalization)."""
    A = array(A, 2)
    m, n = A.shape
    if m < n:
        raise ValueError("need at least as many rows as columns")
    V, Q, R = A.copy(), np.zeros_like(A), np.zeros((n, n))
    tol = np.finfo(float).eps * max(m, n) * np.linalg.norm(A)
    for i in range(n):
        R[i, i] = np.linalg.norm(V[:, i])
        if R[i, i] <= tol:
            raise np.linalg.LinAlgError("rank deficient matrix")
        Q[:, i] = V[:, i] / R[i, i]
        for j in range(i + 1, n):
            R[i, j] = Q[:, i] @ V[:, j]
            V[:, j] -= R[i, j] * Q[:, i]
    return Q, R


@dataclass
class LinearSolveResult:
    x: np.ndarray
    residuals: np.ndarray
    converged: bool
    iterations: int


def conjugate_gradient(A, b, tol=1e-10, max_iter=None):
    """Unpreconditioned CG for symmetric positive definite dense matrices."""
    A, b = _system(A, b)
    positive(tol, "tol")
    if not np.allclose(A, A.T):
        raise ValueError("A must be symmetric")
    np.linalg.cholesky(A)  # Intentional teaching-scale precondition validation.
    max_iter = len(b) * 10 if max_iter is None else max_iter
    integer(max_iter, "max_iter")
    x = np.zeros_like(b)
    r, p = b.copy(), b.copy()
    rr = r @ r
    history = [np.sqrt(rr)]
    target = tol * max(1.0, np.linalg.norm(b))
    for _ in range(max_iter):
        if history[-1] <= target:
            break
        Ap = A @ p
        alpha = rr / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        new_rr = r @ r
        history.append(np.sqrt(new_rr))
        p = r + (new_rr / rr) * p
        rr = new_rr
    # Check actual residual too: recursive residuals can drift in floating point.
    converged = np.linalg.norm(b - A @ x) <= target
    return LinearSolveResult(x, np.array(history), bool(converged), len(history) - 1)
