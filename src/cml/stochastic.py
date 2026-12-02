"""Monte Carlo, finite Markov chains, Brownian paths, and event-driven queues."""

import numpy as np
from ._validation import array, integer, positive


def monte_carlo_integral(f, a, b, n=10000, seed=0, antithetic=False):
    """Uniform integration; n independent units (pairs if antithetic=True).

    Returns estimate and estimated standard error. Pair means, not individual
    correlated evaluations, are the independent units in the antithetic case.
    """
    integer(n, "n", 2)
    if not np.isfinite([a, b]).all() or a >= b:
        raise ValueError("need finite a < b")
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    values = np.asarray(f(a + (b - a) * u), float)
    if antithetic:
        values = (values + np.asarray(f(a + (b - a) * (1 - u)), float)) / 2
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError("f must return one finite value per input")
    values = (b - a) * values
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(n))


def transition_matrix(P):
    P = array(P, 2, "P")
    if P.shape[0] != P.shape[1] or (P < 0).any() or not np.allclose(P.sum(axis=1), 1):
        raise ValueError("P must be square, nonnegative and row stochastic")
    return P / P.sum(axis=1, keepdims=True)


def markov_chain(P, start, steps, seed=0):
    P = transition_matrix(P)
    integer(start, "start", 0)
    integer(steps, "steps", 0)
    if start >= len(P):
        raise ValueError("start outside state space")
    rng = np.random.default_rng(seed)
    states = np.empty(steps + 1, dtype=int)
    states[0] = start
    for i in range(steps):
        states[i + 1] = rng.choice(len(P), p=P[states[i]])
    return states


def stationary_distribution(P):
    """Solve pi P=pi, sum pi=1; require a unique stationary distribution."""
    P = transition_matrix(P)
    A = np.vstack([P.T - np.eye(len(P)), np.ones(len(P))])
    if np.linalg.matrix_rank(A) < len(P):
        raise ValueError("stationary distribution is not unique")
    pi = np.linalg.lstsq(A, np.r_[np.zeros(len(P)), 1.0], rcond=None)[0]
    pi = np.maximum(pi, 0)
    return pi / pi.sum()


def brownian_paths(t, n_paths=100, seed=0):
    """Standard Brownian motion with W(t[0])=0, independent increments."""
    t = array(t, 1)
    integer(n_paths, "n_paths")
    if len(t) < 2 or (np.diff(t) <= 0).any():
        raise ValueError("need increasing times")
    rng = np.random.default_rng(seed)
    increments = rng.normal(size=(n_paths, len(t) - 1)) * np.sqrt(np.diff(t))
    return np.column_stack([np.zeros(n_paths), np.cumsum(increments, axis=1)])


def mm1_queue(arrival_rate, service_rate, customers=10000, warmup=1000, seed=0):
    """FCFS M/M/1 queue, initially empty, using arrival/departure event times.

    Returns customer waiting and sojourn times after discarding warmup arrivals.
    Stability (lambda < mu) is required for the steady-state teaching experiment.
    Observations are correlated; an IID standard-error formula is inappropriate.
    """
    positive(arrival_rate, "arrival_rate")
    positive(service_rate, "service_rate")
    integer(customers, "customers")
    integer(warmup, "warmup", 0)
    if arrival_rate >= service_rate or warmup >= customers:
        raise ValueError("need arrival_rate < service_rate and warmup < customers")
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / arrival_rate, customers))
    service = rng.exponential(1 / service_rate, customers)
    departures, waits = np.empty(customers), np.empty(customers)
    last = 0.0
    for i in range(customers):
        start = max(arrivals[i], last)
        waits[i] = start - arrivals[i]
        last = departures[i] = start + service[i]
    return {
        "waiting": waits[warmup:],
        "sojourn": (departures - arrivals)[warmup:],
        "arrival": arrivals[warmup:],
        "departure": departures[warmup:],
    }
