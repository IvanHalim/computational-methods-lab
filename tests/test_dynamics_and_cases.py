import json
import subprocess
import sys
import numpy as np
import pytest
from numpy.testing import assert_allclose
from cml import timeseries, decisions, experiments


@pytest.mark.parametrize("n", [100, 101])
def test_fft_amplitude(n):
    t = np.arange(n) / n
    freq, amp = timeseries.amplitude_spectrum(2 + 3 * np.sin(2 * np.pi * 7 * t), n)
    assert freq[amp[1:].argmax() + 1] == 7
    assert_allclose(amp[7], 3, atol=1e-12)
    assert_allclose(amp[0], 2)
    assert_allclose(timeseries.moving_average([1, 2, 3, 4], 2), [1.5, 2.5, 3.5])


def test_ar_recovery():
    rng = np.random.default_rng(6)
    x = np.zeros(6000)
    for i in range(1, len(x)):
        x[i] = 0.2 + 0.7 * x[i - 1] + rng.normal(0, 0.3)
    model = timeseries.AutoRegressor().fit(x)
    assert_allclose(model.coefficients_, [0.2, 0.7], atol=0.03)
    forecast = model.forecast(100)
    assert abs(forecast[-1] - model.coefficients_[0] / (1 - model.coefficients_[1])) < 1e-8


def test_kalman_analytic_scalar_and_missing():
    means, cov = timeseries.kalman_filter([[1], [np.nan]], [[1]], [[1]], [[0]], [[1]], [0], [[1]])
    assert_allclose(means, [[0.5], [0.5]])
    assert_allclose(cov[:, 0, 0], [0.5, 0.5])
    result = experiments.tracking()
    assert result["filtered_rmse"] < result["raw_rmse"] * 0.6


def test_planning_and_q_learning():
    P = np.ones((1, 2, 1))
    rewards = np.array([[0.0, 1.0]])
    value = decisions.value_iteration(P, rewards, gamma=0.8)
    policy = decisions.policy_iteration(P, rewards, gamma=0.8)
    assert value.converged and policy.converged
    assert_allclose(value.values, [5], atol=1e-8)
    assert_allclose(policy.values, [5])
    assert value.policy[0] == policy.policy[0] == 1
    q = decisions.q_learning(P, rewards, gamma=0.8, steps=20000, seed=12)
    assert_allclose(q, [[4, 5]], atol=0.03)
    assert not decisions.value_iteration(P, rewards, max_iter=1).converged


@pytest.mark.parametrize("method", ["epsilon", "ucb", "thompson"])
def test_bandit_regret_and_reproducibility(method):
    result = decisions.bernoulli_bandit([0.1, 0.9], steps=1000, method=method, seed=9)
    repeated = decisions.bernoulli_bandit([0.1, 0.9], steps=1000, method=method, seed=9)
    assert_allclose(result["rewards"], repeated["rewards"])
    assert result["pseudo_regret"][-1] < 160
    assert (np.diff(result["pseudo_regret"]) >= 0).all()
    assert_allclose(result["pseudo_regret"][-1], 0.8 * np.sum(result["actions"] == 0))


def test_cross_topic_cases():
    parameter = experiments.parameter_estimation()
    assert abs(parameter["estimated_rate"] - 0.7) < 0.04
    allocation = experiments.resource_allocation()
    assert allocation["fractional_value"] >= allocation["integer_value"]
    assert allocation["integer_value"] == 12
    classification = experiments.classification()
    assert classification["metrics"]["knn"]["accuracy"] > classification["majority_baseline"]
    queue = experiments.queue_capacity()
    assert_allclose(queue["mean_wait"], queue["theory_wait"], rtol=0.2, atol=0.08)
    bandits = experiments.bandit_comparison()
    assert all(v["final_mean"] < 100 for v in bandits["results"].values())
    json.dumps(
        experiments.jsonable({"array": np.arange(3), "scalar": np.float64(1)}), allow_nan=False
    )


def test_cli(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "cml.cli", "list"], capture_output=True, text=True, check=True
    )
    assert "tracking" in result.stdout
    output = tmp_path / "allocation.json"
    subprocess.run(
        [sys.executable, "-m", "cml.cli", "run", "resource-allocation", "--output", str(output)],
        check=True,
        capture_output=True,
    )
    assert json.loads(output.read_text())["resource-allocation"]["integer_value"] == 12


@pytest.mark.parametrize(
    "call",
    [
        lambda: timeseries.moving_average([1, 2], 3),
        lambda: timeseries.AutoRegressor().forecast(2),
        lambda: timeseries.kalman_filter([[1]], [[1]], [[1]], [[-1]], [[1]], [0], [[1]]),
        lambda: decisions.value_iteration(np.ones((1, 1, 1)), [[1]], gamma=1),
        lambda: decisions.bernoulli_bandit([0.5, 1.5]),
        lambda: decisions.q_learning(np.ones((1, 1, 1)), [[1]], epsilon=0),
    ],
)
def test_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()
