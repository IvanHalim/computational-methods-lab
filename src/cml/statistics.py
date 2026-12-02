"""Resampling and basic frequentist inference for independent observations."""

import numpy as np
from scipy.stats import norm
from ._validation import array, integer, positive


def mean_variance(x):
    """Welford's one-pass mean and unbiased sample variance."""
    x = array(x, 1)
    if len(x) < 2:
        raise ValueError("sample variance needs two observations")
    mean, m2 = 0.0, 0.0
    for n, value in enumerate(x, 1):
        delta = value - mean
        mean += delta / n
        m2 += delta * (value - mean)
    return float(mean), float(m2 / (len(x) - 1))


def normal_mean_interval(x, sigma, confidence=0.95):
    """Exact normal-population mean interval when population sigma is KNOWN."""
    x = array(x, 1)
    positive(sigma, "sigma")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0,1)")
    half = norm.ppf((1 + confidence) / 2) * sigma / np.sqrt(len(x))
    return np.array([x.mean() - half, x.mean() + half])


def bootstrap_interval(x, statistic=np.mean, confidence=0.95, n_resamples=2000, seed=0):
    """Percentile bootstrap for an IID sample; returns interval and replicates."""
    x = array(x, 1)
    integer(n_resamples, "n_resamples", 2)
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0,1)")
    rng = np.random.default_rng(seed)
    draws = np.array([statistic(rng.choice(x, len(x), replace=True)) for _ in range(n_resamples)])
    alpha = (1 - confidence) / 2
    return np.quantile(draws, [alpha, 1 - alpha]), draws


def permutation_test(x, y, n_resamples=2000, seed=0):
    """Two-sided randomization test of mean difference under exchangeability.

    Includes the observed arrangement through a +1 correction. This tests a
    distributional exchangeability null, not merely equal means under arbitrary
    unequal distributions.
    """
    x, y = array(x, 1), array(y, 1)
    integer(n_resamples, "n_resamples")
    observed = abs(x.mean() - y.mean())
    pooled = np.concatenate([x, y])
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_resamples):
        shuffled = rng.permutation(pooled)
        extreme += abs(shuffled[: len(x)].mean() - shuffled[len(x) :].mean()) >= observed
    return float((extreme + 1) / (n_resamples + 1))
