"""Time series, spectra, and linear Gaussian state estimation."""

import numpy as np
from ._validation import array, integer, positive


def amplitude_spectrum(x, sample_rate):
    """One-sided rectangular-window FFT amplitudes; includes DC/Nyquist handling."""
    x = array(x, 1)
    positive(sample_rate, "sample_rate")
    amplitude = np.abs(np.fft.rfft(x)) / len(x)
    if len(x) % 2 == 0:
        amplitude[1:-1] *= 2
    else:
        amplitude[1:] *= 2
    return np.fft.rfftfreq(len(x), 1 / sample_rate), amplitude


def moving_average(x, window=5):
    """Causal trailing average in valid mode; output starts at time window-1."""
    x = array(x, 1)
    integer(window, "window")
    if window > len(x):
        raise ValueError("window exceeds series length")
    return np.convolve(x, np.ones(window) / window, mode="valid")


class AutoRegressor:
    """AR(p) least squares with intercept; chronological evaluation is required."""

    def __init__(self, order=1):
        integer(order, "order")
        self.order = order

    def fit(self, x):
        x = array(x, 1)
        if len(x) <= 2 * self.order + 1:
            raise ValueError("insufficient observations for AR order")
        design = np.array([[1.0, *x[i - self.order : i][::-1]] for i in range(self.order, len(x))])
        self.coefficients_ = np.linalg.lstsq(design, x[self.order :], rcond=None)[0]
        self.history_ = x[-self.order :].tolist()
        return self

    def forecast(self, steps):
        integer(steps, "steps")
        if not hasattr(self, "history_"):
            raise ValueError("fit first")
        history = self.history_.copy()
        for _ in range(steps):
            history.append(
                float(self.coefficients_[0] + self.coefficients_[1:] @ history[-self.order :][::-1])
            )
        return np.array(history[-steps:])


def kalman_filter(observations, F, H, Q, R, x0, P0):
    """Linear Kalman filter; predict then update for each observation.

    x0/P0 describe the state BEFORE the first F transition. Q/P0 are PSD, R is
    positive definite. A completely missing row (all NaN) skips its update;
    partially missing rows are rejected. Joseph form preserves PSD numerically.
    """
    x = array(x0, 1).copy()
    P = array(P0, 2).copy()
    F, H, Q, R = [array(a, 2) for a in [F, H, Q, R]]
    n, m = len(x), H.shape[0]
    z = np.asarray(observations, dtype=float)
    if z.ndim != 2 or len(z) == 0 or z.shape[1] != m or np.isinf(z).any():
        raise ValueError("observations must have shape (time, measurement dimension)")
    if (
        F.shape != (n, n)
        or H.shape[1] != n
        or P.shape != (n, n)
        or Q.shape != (n, n)
        or R.shape != (m, m)
    ):
        raise ValueError("inconsistent state-space dimensions")
    for matrix in [P, Q, R]:
        if not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(matrix).min() < -1e-12:
            raise ValueError("covariances must be symmetric positive semidefinite")
    np.linalg.cholesky(R)
    means, covariances = [], []
    for observation in z:
        x, P = F @ x, F @ P @ F.T + Q
        if np.isnan(observation).any() and not np.isnan(observation).all():
            raise ValueError("partial missing observations are not supported")
        if not np.isnan(observation).all():
            innovation = observation - H @ x
            S = H @ P @ H.T + R
            K = np.linalg.solve(S, H @ P).T
            x += K @ innovation
            correction = np.eye(n) - K @ H
            P = correction @ P @ correction.T + K @ R @ K.T
        P = (P + P.T) / 2
        means.append(x.copy())
        covariances.append(P.copy())
    return np.array(means), np.array(covariances)
