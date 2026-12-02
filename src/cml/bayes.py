"""Conjugacy, log-space MCMC, Gaussian mean-field inference, and diagnostics."""

from dataclasses import dataclass
import numpy as np
from ._validation import array, integer, positive


def beta_binomial_update(successes, trials, alpha=1.0, beta=1.0):
    integer(trials, "trials", 0)
    integer(successes, "successes", 0)
    positive(alpha, "alpha")
    positive(beta, "beta")
    if successes > trials:
        raise ValueError("successes cannot exceed trials")
    return alpha + successes, beta + trials - successes


@dataclass
class MCMCResult:
    samples: np.ndarray
    acceptance_rate: float


def metropolis_hastings(log_density, x0, n_samples=5000, burn_in=500, scale=1.0, seed=0):
    """Symmetric Gaussian random-walk MH; no general asymmetric proposal support."""
    integer(n_samples, "n_samples")
    integer(burn_in, "burn_in", 0)
    positive(scale, "scale")
    x = array(np.atleast_1d(x0), 1).copy()
    logp = float(log_density(x))
    if not np.isfinite(logp):
        raise ValueError("initial state must have finite log density")
    rng = np.random.default_rng(seed)
    samples = np.empty((n_samples, len(x)))
    accepted = 0
    for i in range(n_samples + burn_in):
        candidate = x + rng.normal(0, scale, len(x))
        proposal_logp = float(log_density(candidate))
        if np.isnan(proposal_logp) or proposal_logp == np.inf:
            raise ValueError("log density must be finite or negative infinity")
        if np.log(max(rng.random(), np.finfo(float).tiny)) < proposal_logp - logp:
            x, logp = candidate, proposal_logp
            if i >= burn_in:
                accepted += 1
        if i >= burn_in:
            samples[i - burn_in] = x
    return MCMCResult(samples, accepted / n_samples)


def gibbs_gaussian(mean, covariance, n_samples=5000, burn_in=500, seed=0):
    """Coordinate Gibbs sampler using Gaussian precision-matrix conditionals."""
    mean, covariance = array(mean, 1), array(covariance, 2)
    integer(n_samples, "n_samples")
    integer(burn_in, "burn_in", 0)
    if covariance.shape != (len(mean), len(mean)) or not np.allclose(covariance, covariance.T):
        raise ValueError("covariance must be symmetric and match mean")
    np.linalg.cholesky(covariance)
    precision = np.linalg.solve(covariance, np.eye(len(mean)))
    rng = np.random.default_rng(seed)
    x = mean.copy()
    samples = np.empty((n_samples, len(x)))
    for i in range(n_samples + burn_in):
        for j in range(len(x)):
            residual = precision[j] @ (x - mean) - precision[j, j] * (x[j] - mean[j])
            conditional_mean = mean[j] - residual / precision[j, j]
            x[j] = rng.normal(conditional_mean, np.sqrt(1 / precision[j, j]))
        if i >= burn_in:
            samples[i - burn_in] = x
    return samples


def autocorrelation(x, max_lag=100):
    """Biased normalized autocorrelation, including lag zero."""
    x = array(x, 1)
    integer(max_lag, "max_lag", 0)
    if max_lag >= len(x):
        raise ValueError("max_lag must be less than sample count")
    centered = x - x.mean()
    energy = centered @ centered
    if energy == 0:
        raise ValueError("autocorrelation undefined for a constant chain")
    return np.array([centered[: len(x) - k] @ centered[k:] / energy for k in range(max_lag + 1)])


def effective_sample_size(x, max_lag=None):
    """Conservative initial-positive-pair ESS estimate, capped at sample count.

    This is a single-chain heuristic, not a convergence certificate. Truncating
    max_lag can miss slow correlations. Inspect multiple chains and traces too.
    """
    x = array(x, 1)
    if len(x) < 4:
        raise ValueError("need at least four samples")
    max_lag = min(len(x) - 1, 1000) if max_lag is None else max_lag
    rho = autocorrelation(x, max_lag)
    pair_sum = 0.0
    for k in range(0, len(rho) - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair <= 0:
            break
        pair_sum += pair
    tau = max(1.0, -1.0 + 2 * pair_sum)
    return float(len(x) / tau)


def mean_field_gaussian(mean, covariance):
    """Optimal factorized Gaussian q for KL(q||p), with Gaussian target p.

    Analytic variational solution: means equal target means; factor variances
    are inverse diagonal precision entries, NOT target marginal variances.
    """
    mean, covariance = array(mean, 1), array(covariance, 2)
    if covariance.shape != (len(mean), len(mean)) or not np.allclose(covariance, covariance.T):
        raise ValueError("covariance must be symmetric and match mean")
    np.linalg.cholesky(covariance)
    precision = np.linalg.solve(covariance, np.eye(len(mean)))
    return mean.copy(), 1 / np.diag(precision)


def rejection_uniform(density, bounds, envelope, n_samples=1000, max_proposals=100000, seed=0):
    """Rejection sampling on finite support with known density upper bound.

    envelope bounds the unnormalized density directly, not p/q. The caller must
    establish this global bound analytically; observed checks cannot prove it.
    """
    a, b = array(bounds, 1)
    positive(envelope, "envelope")
    integer(n_samples, "n_samples")
    integer(max_proposals, "max_proposals")
    if a >= b:
        raise ValueError("need a < b")
    rng, samples = np.random.default_rng(seed), []
    for _ in range(max_proposals):
        x = rng.uniform(a, b)
        value = density(x)
        if not np.isfinite(value) or not 0 <= value <= envelope:
            raise ValueError("density violates the nonnegative envelope")
        if rng.uniform(0, envelope) <= value:
            samples.append(x)
            if len(samples) == n_samples:
                return np.array(samples)
    raise RuntimeError("proposal budget exhausted; inspect the envelope")


def slice_sample(log_density, x0, bounds, n_samples=2000, burn_in=200, seed=0):
    """Univariate slice sampling with shrinkage over a fixed finite support.

    Each iteration starts with the entire support as its bracket. This avoids
    an unbounded stepping-out loop, but may be inefficient on wide supports.
    The target is zero outside bounds. The shrink loop is capped at 1000 trials.
    """
    a, b = array(bounds, 1)
    integer(n_samples, "n_samples")
    integer(burn_in, "burn_in", 0)
    if not a < x0 < b or not np.isfinite(log_density(x0)):
        raise ValueError("x0 must be inside bounds with finite log density")
    rng, x = np.random.default_rng(seed), float(x0)
    samples = np.empty(n_samples)
    for i in range(n_samples + burn_in):
        height = float(log_density(x)) - rng.exponential()
        left, right = a, b
        for _ in range(1000):
            candidate = rng.uniform(left, right)
            logp = float(log_density(candidate))
            if np.isnan(logp) or logp == np.inf:
                raise ValueError("log density must be finite or negative infinity")
            if logp >= height:
                x = candidate
                break
            if candidate < x:
                left = candidate
            else:
                right = candidate
        else:
            raise RuntimeError("slice shrinkage budget exhausted")
        if i >= burn_in:
            samples[i - burn_in] = x
    return samples
