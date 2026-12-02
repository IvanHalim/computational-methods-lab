import numpy as np
import pytest
from numpy.testing import assert_allclose
from cml import stochastic, bayes


def test_monte_carlo_standard_error_and_antithetics():
    estimate, se = stochastic.monte_carlo_integral(np.exp, 0, 1, n=20000, seed=12)
    assert abs(estimate - (np.e - 1)) < 4 * se
    estimate, se = stochastic.monte_carlo_integral(lambda x: x, 0, 1, n=100, antithetic=True)
    assert_allclose(estimate, 0.5)
    assert se < 1e-16


def test_markov_chain_and_brownian_moments():
    P = np.array([[0.9, 0.1], [0.2, 0.8]])
    pi = stochastic.stationary_distribution(P)
    assert_allclose(pi, [2 / 3, 1 / 3])
    assert_allclose(pi @ P, pi)
    chain = stochastic.markov_chain(P, 0, 40000, seed=43)
    assert abs(chain.mean() - 1 / 3) < 0.03
    paths = stochastic.brownian_paths(np.linspace(0, 2, 101), 10000, seed=42)
    assert abs(paths[:, -1].mean()) < 0.05
    assert abs(paths[:, -1].var() - 2) < 0.1


def test_queue_theory():
    results = stochastic.mm1_queue(0.5, 1, customers=100000, warmup=5000, seed=35)
    assert abs(results["waiting"].mean() - 1) < 0.1
    assert abs(results["sojourn"].mean() - 2) < 0.12
    assert (results["departure"] >= results["arrival"]).all()
    assert (results["waiting"] >= 0).all()


def test_beta_update():
    assert bayes.beta_binomial_update(3, 10, 2, 4) == (5, 11)
    assert bayes.beta_binomial_update(0, 0) == (1, 1)


@pytest.mark.parametrize("seed", [11, 32])
def test_mh_known_normal(seed):
    result = bayes.metropolis_hastings(
        lambda x: -0.5 * ((x[0] - 2) / 1.5) ** 2, [0], n_samples=20000, scale=1.5, seed=seed
    )
    x = result.samples[:, 0]
    assert abs(x.mean() - 2) < 0.12
    assert abs(x.var() - 2.25) < 0.25
    assert 0.4 < result.acceptance_rate < 0.85
    assert 50 < bayes.effective_sample_size(x) <= len(x)


def test_mh_bounded_support():
    def logp(x):
        return 0.0 if abs(x[0]) <= 1 else -np.inf

    result = bayes.metropolis_hastings(logp, [0], n_samples=8000, seed=5)
    assert (abs(result.samples) <= 1).all()
    assert abs(result.samples.mean()) < 0.06


def test_gibbs_covariance_and_variational_variance():
    mean, covariance = [1, -2], np.array([[1, 0.7], [0.7, 2]])
    samples = bayes.gibbs_gaussian(mean, covariance, n_samples=20000, seed=4)
    assert_allclose(samples.mean(axis=0), mean, atol=0.07)
    assert_allclose(np.cov(samples.T), covariance, atol=0.08)
    q_mean, q_var = bayes.mean_field_gaussian(mean, covariance)
    assert_allclose(q_mean, mean)
    assert (q_var < np.diag(covariance)).all()
    assert_allclose(q_var, 1 / np.diag(np.linalg.inv(covariance)))


def test_diagnostics_and_rejection():
    rng = np.random.default_rng(10)
    x = rng.normal(size=5000)
    assert bayes.effective_sample_size(x) > 3000
    assert bayes.autocorrelation(x)[0] == pytest.approx(1)
    samples = bayes.rejection_uniform(lambda x: 2 * x, [0, 1], 2, n_samples=10000, seed=10)
    assert abs(samples.mean() - 2 / 3) < 0.015
    with pytest.raises(RuntimeError):
        bayes.rejection_uniform(lambda x: 0, [0, 1], 1, max_proposals=5)


def test_slice_known_truncated_normal():
    from scipy.stats import truncnorm

    samples = bayes.slice_sample(lambda x: -x * x / 2, 0, [-2, 2], n_samples=12000, seed=14)
    assert abs(samples.mean()) < 0.04
    assert abs(samples.var() - truncnorm.var(-2, 2)) < 0.04
    assert (abs(samples) < 2).all()


@pytest.mark.parametrize(
    "call",
    [
        lambda: stochastic.stationary_distribution(np.eye(2)),
        lambda: stochastic.markov_chain([[1, 1], [0, 1]], 0, 2),
        lambda: stochastic.mm1_queue(2, 1),
        lambda: stochastic.brownian_paths([0, 0]),
        lambda: bayes.beta_binomial_update(3, 2),
        lambda: bayes.metropolis_hastings(lambda x: np.nan, [0]),
        lambda: bayes.effective_sample_size([1] * 10),
        lambda: bayes.rejection_uniform(lambda x: 2, [0, 1], 1),
    ],
)
def test_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()
