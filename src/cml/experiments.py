"""Deterministic cross-topic experiments; no network, external files, or API keys."""

import numpy as np
from scipy.optimize import minimize_scalar, linprog
from .calculus import solve_ode
from .timeseries import kalman_filter
from .discrete import knapsack
from .supervised import Standardizer, LogisticRegression, KNNClassifier, GaussianNB
from .statistics import bootstrap_interval
from .stochastic import mm1_queue
from .decisions import bernoulli_bandit


def tracking(seed=42):
    """Estimate constant-velocity motion from noisy position observations."""
    rng = np.random.default_rng(seed)
    t = np.arange(1, 101, dtype=float)
    truth = 0.5 * t
    observations = truth + rng.normal(0, 2, len(t))
    means, covariance = kalman_filter(
        observations[:, None],
        [[1, 1], [0, 1]],
        [[1, 0]],
        np.diag([0.001, 0.001]),
        [[4]],
        [0, 0],
        np.diag([4, 1]),
    )
    return {
        "time": t,
        "truth": truth,
        "observations": observations,
        "estimate": means[:, 0],
        "std": np.sqrt(covariance[:, 0, 0]),
        "raw_rmse": float(np.sqrt(np.mean((observations - truth) ** 2))),
        "filtered_rmse": float(np.sqrt(np.mean((means[:, 0] - truth) ** 2))),
    }


def parameter_estimation(seed=42):
    """Fit an exponential decay rate via an RK4 forward model; profile SSE."""
    rng = np.random.default_rng(seed)
    time = np.linspace(0, 5, 60)
    true_rate, sigma = 0.7, 0.03
    observations = np.exp(-true_rate * time) + rng.normal(0, sigma, len(time))

    def forward(rate):
        return solve_ode(lambda t, y: -rate * y, [1.0], time)[:, 0]

    def objective(rate):
        return np.sum((forward(rate) - observations) ** 2)

    result = minimize_scalar(objective, bounds=(0.05, 2), method="bounded")
    if not result.success:
        raise RuntimeError(result.message)
    grid = np.linspace(0.5, 0.9, 100)
    return {
        "time": time,
        "observations": observations,
        "prediction": forward(result.x),
        "true_rate": true_rate,
        "estimated_rate": float(result.x),
        "rate_grid": grid,
        "sse": np.array([objective(rate) for rate in grid]),
        "noise_sigma": sigma,
    }


def resource_allocation(seed=42):
    """Compare a fractional resource-allocation relaxation with 0/1 knapsack."""
    # seed accepted to keep the experiment API uniform; this case is deterministic.
    weights, values, capacity = np.array([2, 3, 4, 5]), np.array([3, 4, 5, 8]), 8
    relaxation = linprog(
        -values, A_ub=weights[None], b_ub=[capacity], bounds=(0, 1), method="highs"
    )
    if not relaxation.success:
        raise RuntimeError(relaxation.message)
    optimum, selected = knapsack(weights, values, capacity)
    capacities = np.arange(1, 15)
    frontier = np.array([knapsack(weights, values, int(c))[0] for c in capacities])
    return {
        "weights": weights,
        "values": values,
        "capacity": capacity,
        "fractional_solution": relaxation.x,
        "fractional_value": float(-relaxation.fun),
        "integer_value": optimum,
        "selected": selected,
        "capacities": capacities,
        "frontier": frontier,
    }


def classification(seed=42):
    """Nonlinear classification with irrelevant features and a held-out test set."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(600, 4))
    probability = 1 / (1 + np.exp(-3 * (X[:, 0] * X[:, 1])))
    y = (rng.random(len(X)) < probability).astype(int)
    indices = rng.permutation(len(X))
    train, test = indices[:400], indices[400:]
    scaler = Standardizer().fit(X[train])
    A, B = scaler.transform(X[train]), scaler.transform(X[test])
    metrics = {}
    for name, model in {
        "logistic": LogisticRegression(),
        "knn": KNNClassifier(15),
        "naive_bayes": GaussianNB(),
    }.items():
        model.fit(A, y[train])
        p = model.predict_proba(B)[:, 1]
        correct = ((p >= 0.5) == y[test]).astype(float)
        interval, _ = bootstrap_interval(correct, n_resamples=1000, seed=seed)
        metrics[name] = {
            "accuracy": float(correct.mean()),
            "brier": float(np.mean((p - y[test]) ** 2)),
            "accuracy_interval": interval,
        }
    return {
        "X_test": X[test],
        "y_test": y[test],
        "metrics": metrics,
        "majority_baseline": float(np.mean(y[test] == np.argmax(np.bincount(y[train])))),
    }


def queue_capacity(seed=42):
    """Independent queue replications across service rates, compared with M/M/1 theory."""
    arrival, rates = 0.8, np.array([1.0, 1.2, 1.5, 2.0])
    children = np.random.SeedSequence(seed).spawn(len(rates) * 8)
    replications = []
    for j, rate in enumerate(rates):
        replications.append(
            [
                mm1_queue(arrival, rate, customers=6000, warmup=1000, seed=children[j * 8 + k])[
                    "waiting"
                ].mean()
                for k in range(8)
            ]
        )
    replications = np.array(replications)
    return {
        "arrival_rate": arrival,
        "service_rates": rates,
        "replications": replications,
        "mean_wait": replications.mean(axis=1),
        "replication_se": replications.std(axis=1, ddof=1) / np.sqrt(8),
        "theory_wait": arrival / (rates * (rates - arrival)),
    }


def bandit_comparison(seed=42):
    """Compare distributions of cumulative pseudo-regret over independent runs."""
    probabilities, steps, repeats = [0.25, 0.4, 0.65], 1000, 20
    results = {}
    for method in ["epsilon", "ucb", "thompson"]:
        curves = np.array(
            [
                bernoulli_bandit(probabilities, steps, method, seed=seed + i)["pseudo_regret"]
                for i in range(repeats)
            ]
        )
        results[method] = {
            "mean_curve": curves.mean(axis=0),
            "final_regret": curves[:, -1],
            "final_mean": float(curves[:, -1].mean()),
        }
    return {"probabilities": probabilities, "steps": steps, "repeats": repeats, "results": results}


EXPERIMENTS = {
    "tracking": tracking,
    "parameter-estimation": parameter_estimation,
    "resource-allocation": resource_allocation,
    "classification": classification,
    "queue-capacity": queue_capacity,
    "bandits": bandit_comparison,
}


def jsonable(value):
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value
