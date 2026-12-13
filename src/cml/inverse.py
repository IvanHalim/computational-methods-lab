"""Exponential decay with an unknown starting amplitude and optional sensor offset."""

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from ._validation import array, integer, positive
from .calculus import solve_ode


def _times(time):
    time = array(time, 1, "time")
    if time[0] < 0 or np.any(np.diff(time) <= 0):
        raise ValueError("measurement times must be nonnegative and strictly increasing")
    return time


def _parameters(parameters):
    theta = array(parameters, 1, "parameters")
    if len(theta) not in {2, 3} or np.any(theta[:2] <= 0):
        raise ValueError("supply positive amplitude, positive rate and optionally a sensor offset")
    return theta


def decay_curve(time, parameters, *, method="exact", substeps=1):
    """Predict A exp(-kt) + c. Integrate from t=0 even for late-only query times.

    For Euler/RK4, substeps divides each interval between supplied times.
    Include the full measurement grid when comparing discretizations.
    """
    time, theta = _times(time), _parameters(parameters)
    amplitude, rate = theta[:2]
    offset = theta[2] if len(theta) == 3 else 0.0
    integer(substeps, "substeps")
    if method == "exact":
        return amplitude * np.exp(-rate * time) + offset
    if method not in {"euler", "rk4"}:
        raise ValueError("method must be exact, euler or rk4")
    knots = time if time[0] == 0 else np.r_[0.0, time]
    if len(knots) == 1:
        return np.array([amplitude + offset])
    pieces = np.linspace(knots[:-1], knots[1:], substeps, endpoint=False, axis=1)
    grid = np.r_[pieces.ravel(), knots[-1]]
    states = solve_ode(lambda t, x: -rate * x, [amplitude], grid, method)
    return states[::substeps, 0][-len(time) :] + offset


def decay_sensitivity(time, parameters):
    """Physical-unit Jacobian of the exact mean, one measurement per row."""
    time, theta = _times(time), _parameters(parameters)
    basis = np.exp(-theta[1] * time)
    columns = [basis, -time * theta[0] * basis]
    if len(theta) == 3:
        columns.append(np.ones_like(time))
    return np.column_stack(columns)


def fit_decay(time, observations, sigma, *, fit_offset=False, method="exact", substeps=1):
    """Known IID Gaussian noise. Fit only the supplied data using SciPy least squares.

    covariance is the local linearization at an interior full-rank estimate.
    A bound or a rank-deficient local fit invalidates that approximation.
    """
    time, observations = _times(time), array(observations, 1, "observations")
    positive(sigma, "sigma")
    start = [max(observations[0], sigma), 1.0]
    lower = [0.0, 0.0]
    if fit_offset:
        start.append(0.0)
        lower.append(-np.inf)
    if observations.shape != time.shape or len(time) < len(start):
        raise ValueError("need matching times and at least as many measurements as parameters")

    def residual(theta):
        return (decay_curve(time, theta, method=method, substeps=substeps) - observations) / sigma

    def jacobian(theta):
        return decay_sensitivity(time, theta) / sigma

    fit = least_squares(
        residual,
        start,
        jac=jacobian if method == "exact" else "3-point",
        bounds=(lower, np.inf),
        x_scale="jac",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    _, singular, vt = np.linalg.svd(fit.jac, full_matrices=False)
    threshold = np.finfo(float).eps * max(fit.jac.shape) * singular[0]
    if singular[-1] <= threshold or np.any(fit.active_mask):
        raise ValueError("local covariance needs an interior estimate and full-rank sensitivity")
    scaled = vt.T / singular
    return {
        "parameters": fit.x,
        "covariance": scaled @ scaled.T,
        "singular_values": singular,
        "residuals": -fit.fun * sigma,
        "weighted_sse": float(fit.fun @ fit.fun),
    }


def _measurement_design():
    time = np.linspace(0, 6, 31)
    return time, time <= 4, np.array([1.4, 0.65]), 0.04, 0.18


def decay_investigation(seed=42):
    """Fit the first 21 measurements, evaluate the last 10. Paired sensor scenarios."""
    time, train, truth, sigma, offset = _measurement_design()
    noise = np.random.default_rng(seed).normal(0, sigma, len(time))
    observed = decay_curve(time, truth) + noise
    fit = fit_decay(time[train], observed[train], sigma)
    z = norm.ppf(0.975)
    se = np.sqrt(np.diag(fit["covariance"]))
    scenarios = {}
    for name, sensor_offset, estimate_offset in [
        ("clean", 0.0, False),
        ("unmodeled_offset", offset, False),
        ("modeled_offset", offset, True),
    ]:
        response = observed + sensor_offset
        model = (
            fit
            if name == "clean"
            else fit_decay(time[train], response[train], sigma, fit_offset=estimate_offset)
        )
        prediction = decay_curve(time, model["parameters"])
        residual = response - prediction
        J = decay_sensitivity(time, model["parameters"])
        mean_variance = np.einsum("ij,jk,ik->i", J, model["covariance"], J)
        scenarios[name] = {
            **model,
            "observations": response,
            "prediction": prediction,
            "observation_half_width": z * np.sqrt(mean_variance + sigma**2),
            "train_rmse": float(np.sqrt(np.mean(residual[train] ** 2))),
            "test_rmse": float(np.sqrt(np.mean(residual[~train] ** 2))),
            "test_mean_residual": float(residual[~train].mean()),
        }
    grid_study = []
    for method in ("euler", "rk4"):
        for substeps in (1, 2, 4, 8):
            model = fit_decay(time[train], observed[train], sigma, method=method, substeps=substeps)
            at_truth = decay_curve(time[train], truth, method=method, substeps=substeps)
            grid_study.append(
                {
                    "method": method,
                    "substeps": substeps,
                    "step": float((time[1] - time[0]) / substeps),
                    "rhs_calls_per_forward": (train.sum() - 1)
                    * substeps
                    * (4 if method == "rk4" else 1),
                    "max_forward_error": float(
                        np.max(abs(at_truth - decay_curve(time[train], truth)))
                    ),
                    "rate_shift_from_exact_fit": float(
                        model["parameters"][1] - fit["parameters"][1]
                    ),
                }
            )
    designs = {}
    for name, design in [
        ("early", np.linspace(0, 0.2, 21)),
        ("spread", time[train]),
        ("late", np.linspace(3.8, 4, 21)),
    ]:
        # Log-parameter sensitivities compare equal fractional changes of A and k.
        J = decay_sensitivity(design, truth) * truth / sigma
        singular = np.linalg.svd(J, compute_uv=False)
        designs[name] = {
            "singular_values": singular,
            "condition": float(singular[0] / singular[-1]),
        }
    return {
        "time": time,
        "train": train,
        "truth": truth,
        "sigma": sigma,
        "sensor_offset": offset,
        "parameter_interval": np.column_stack(
            [fit["parameters"] - z * se, fit["parameters"] + z * se]
        ),
        "designs": designs,
        "grid_study": grid_study,
        "scenarios": scenarios,
    }


def decay_replications(seed=42, repeats=24):
    """Independent whole datasets for local interval coverage and forecast error."""
    integer(repeats, "repeats", 2)
    time, train, truth, sigma, offset = _measurement_design()
    mean = decay_curve(time, truth)
    estimates, errors, covered, paired_mse_gain = [], [], [], []
    for child in np.random.SeedSequence(seed).spawn(repeats):
        y = mean + np.random.default_rng(child).normal(0, sigma, len(time))
        model = fit_decay(time[train], y[train], sigma)
        se = np.sqrt(np.diag(model["covariance"]))
        estimates.append(model["parameters"])
        errors.append(se)
        covered.append(abs(model["parameters"] - truth) <= norm.ppf(0.975) * se)
        shifted = y + offset
        mse = []
        for fit_offset in (False, True):
            model = fit_decay(time[train], shifted[train], sigma, fit_offset=fit_offset)
            residual = shifted[~train] - decay_curve(time[~train], model["parameters"])
            mse.append(np.mean(residual**2))
        paired_mse_gain.append(mse[0] - mse[1])
    return {
        "repeats": repeats,
        "truth": truth,
        "mean_estimate": np.mean(estimates, axis=0),
        "between_fit_sd": np.std(estimates, axis=0, ddof=1),
        "mean_local_se": np.mean(errors, axis=0),
        "interval_hits": np.sum(covered, axis=0),
        "paired_test_mse_gain": np.mean(paired_mse_gain),
        "paired_gain_mcse": np.std(paired_mse_gain, ddof=1) / np.sqrt(repeats),
    }
