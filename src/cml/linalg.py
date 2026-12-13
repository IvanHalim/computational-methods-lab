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


def modified_gram_schmidt(A, *, reorthogonalize=False):
    """Thin QR. An optional second MGS sweep corrects the new column before scaling."""
    A = array(A, 2)
    m, n = A.shape
    if m < n:
        raise ValueError("need at least as many rows as columns")
    V, Q, R = A.copy(), np.zeros_like(A), np.zeros((n, n))
    tol = np.finfo(float).eps * max(m, n) * np.linalg.norm(A)
    for i in range(n):
        if reorthogonalize:
            for k in range(i):
                correction = Q[:, k] @ V[:, i]
                V[:, i] -= correction * Q[:, k]
                R[k, i] += correction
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


def conjugate_gradient(A, b, tol=1e-10, max_iter=None, *, preconditioner=None):
    """Dense SPD conjugate gradients, optionally with a Jacobi preconditioner.

    residuals contains recursive Euclidean norms from iteration zero. The
    convergence flag uses the recomputed norm and tol * max(1, ||b||_2).
    A dense Cholesky check precedes the iteration.
    """
    A, b = _system(A, b)
    positive(tol, "tol")
    if np.linalg.norm(A - A.T, np.inf) > 1e-12 * np.linalg.norm(A, np.inf):
        raise ValueError("A must be symmetric")
    if preconditioner not in {None, "jacobi"}:
        raise ValueError("preconditioner must be None or 'jacobi'")
    np.linalg.cholesky(A)  # Intentional teaching-scale precondition validation.
    max_iter = len(b) * 10 if max_iter is None else max_iter
    integer(max_iter, "max_iter")
    x = np.zeros_like(b)
    diagonal = A.diagonal() if preconditioner == "jacobi" else 1.0
    r = b.copy()
    z = r / diagonal
    p = z.copy()
    rz = r @ z
    history = [np.linalg.norm(r)]
    target = tol * max(1.0, np.linalg.norm(b))
    for _ in range(max_iter):
        if history[-1] <= target:
            break
        Ap = A @ p
        alpha = rz / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        history.append(np.linalg.norm(r))
        z = r / diagonal
        new_rz = r @ z
        p = z + (new_rz / rz) * p
        rz = new_rz
    # Check actual residual too: recursive residuals can drift in floating point.
    converged = np.linalg.norm(b - A @ x) <= target
    return LinearSolveResult(x, np.array(history), bool(converged), len(history) - 1)
