"""Finite discounted MDPs and stationary Bernoulli bandits."""

from dataclasses import dataclass
import numpy as np
from ._validation import array, integer, positive


def _mdp(P, rewards, gamma):
    P, rewards = array(P, 3), array(rewards, 2)
    if (
        P.shape[0] != P.shape[2]
        or P.shape[:2] != rewards.shape
        or (P < 0).any()
        or not np.allclose(P.sum(axis=2), 1)
    ):
        raise ValueError("P must be (state,action,next_state), stochastic, with R(state,action)")
    if not 0 <= gamma < 1:
        raise ValueError("discount gamma must lie in [0,1)")
    return P / P.sum(axis=2, keepdims=True), rewards


@dataclass
class PlanningResult:
    values: np.ndarray
    policy: np.ndarray
    residuals: np.ndarray
    converged: bool


def value_iteration(P, rewards, gamma=0.95, tol=1e-10, max_iter=10000):
    """Bellman optimality iteration. Residual / (1-gamma) bounds value error."""
    P, rewards = _mdp(P, rewards, gamma)
    positive(tol, "tol")
    integer(max_iter, "max_iter")
    values, residuals = np.zeros(len(P)), []
    for _ in range(max_iter):
        q = rewards + gamma * np.einsum("sak,k->sa", P, values)
        updated = q.max(axis=1)
        residuals.append(np.max(abs(updated - values)))
        values = updated
        if residuals[-1] <= tol:
            break
    q = rewards + gamma * np.einsum("sak,k->sa", P, values)
    residual = np.max(abs(q.max(axis=1) - values))
    return PlanningResult(values, q.argmax(axis=1), np.array(residuals), bool(residual <= tol))


def policy_iteration(P, rewards, gamma=0.95, max_iter=1000):
    P, rewards = _mdp(P, rewards, gamma)
    integer(max_iter, "max_iter")
    policy, residuals = np.zeros(len(P), dtype=int), []
    states = np.arange(len(P))
    for _ in range(max_iter):
        values = np.linalg.solve(
            np.eye(len(P)) - gamma * P[states, policy], rewards[states, policy]
        )
        q = rewards + gamma * np.einsum("sak,k->sa", P, values)
        new_policy = q.argmax(axis=1)
        residuals.append(np.max(abs(q.max(axis=1) - values)))
        if np.array_equal(new_policy, policy):
            return PlanningResult(values, policy, np.array(residuals), True)
        policy = new_policy
    values = np.linalg.solve(np.eye(len(P)) - gamma * P[states, policy], rewards[states, policy])
    return PlanningResult(values, policy, np.array(residuals), False)


def bernoulli_bandit(probabilities, steps=2000, method="thompson", epsilon=0.1, seed=0):
    """Stationary independent Bernoulli arms; returns realized rewards and pseudo-regret."""
    probabilities = array(probabilities, 1)
    integer(steps, "steps")
    if ((probabilities < 0) | (probabilities > 1)).any() or not 0 <= epsilon <= 1:
        raise ValueError("probabilities and epsilon must lie in [0,1]")
    if method not in {"thompson", "ucb", "epsilon"}:
        raise ValueError("unknown bandit method")
    rng = np.random.default_rng(seed)
    counts, wins = np.zeros(len(probabilities)), np.zeros(len(probabilities))
    actions, rewards = np.empty(steps, dtype=int), np.empty(steps)
    for t in range(steps):
        if method == "thompson":
            action = rng.beta(1 + wins, 1 + counts - wins).argmax()
        elif method == "ucb":
            action = (
                np.argmin(counts)
                if (counts == 0).any()
                else np.argmax(wins / counts + np.sqrt(2 * np.log(t + 1) / counts))
            )
        else:
            action = (
                rng.integers(len(counts))
                if rng.random() < epsilon
                else np.argmax(wins / np.maximum(counts, 1))
            )
        reward = rng.random() < probabilities[action]
        counts[action] += 1
        wins[action] += reward
        actions[t], rewards[t] = action, reward
    return {
        "actions": actions,
        "rewards": rewards,
        "pseudo_regret": np.cumsum(probabilities.max() - probabilities[actions]),
    }


def q_learning(P, rewards, gamma=0.95, steps=50000, epsilon=0.2, seed=0):
    """Tabular Q-learning with random state resets for full state coverage.

    Samples one transition per update from the supplied finite model, receives
    deterministic R(s,a), and uses count^-0.6 step sizes. This is a generative-
    model experiment, not an environment/episode framework.
    """
    P, rewards = _mdp(P, rewards, gamma)
    integer(steps, "steps")
    if not 0 < epsilon <= 1:
        raise ValueError("epsilon must lie in (0,1]")
    rng = np.random.default_rng(seed)
    q, counts = np.zeros_like(rewards), np.zeros_like(rewards)
    for _ in range(steps):
        state = rng.integers(len(P))
        action = rng.integers(P.shape[1]) if rng.random() < epsilon else q[state].argmax()
        nxt = rng.choice(len(P), p=P[state, action])
        counts[state, action] += 1
        rate = counts[state, action] ** -0.6
        q[state, action] += rate * (
            rewards[state, action] + gamma * q[nxt].max() - q[state, action]
        )
    return q
