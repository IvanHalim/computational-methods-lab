import math
from itertools import permutations
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.spatial.distance import cdist
from cml import numerics, linalg, calculus, statistics, optimization, discrete


def test_compensation_and_roots():
    values = [1.0] + [1e-16] * 10000
    assert numerics.kahan_sum(values) == math.fsum(values)
    roots = numerics.quadratic_roots(1, 1e8, 1)
    assert_allclose(roots.prod(), 1, rtol=1e-14)
    assert_allclose(roots.sum(), -1e8, rtol=1e-14)
    assert_allclose(numerics.quadratic_roots(1, 0, 0), [0, 0])
    assert numerics.relative_error([1, 0], [0, 0]) == 1


def test_finite_gradient():
    x = np.array([1.2, -0.7])
    assert_allclose(
        numerics.finite_gradient(lambda z: z[0] ** 3 + np.sin(z[1]), x),
        [3 * x[0] ** 2, np.cos(x[1])],
        rtol=1e-8,
    )


@pytest.mark.parametrize("seed", range(5))
def test_linear_solvers(seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(8, 8))
    b = rng.normal(size=8)
    assert_allclose(linalg.gaussian_elimination(A, b), np.linalg.solve(A, b), rtol=1e-9, atol=1e-10)
    Q, R = linalg.modified_gram_schmidt(rng.normal(size=(12, 6)))
    assert_allclose(Q.T @ Q, np.eye(6), atol=1e-12)
    assert_allclose(R, np.triu(R), atol=1e-12)
    spd = A.T @ A + np.eye(8)
    result = linalg.conjugate_gradient(spd, b)
    assert result.converged
    assert_allclose(spd @ result.x, b, atol=1e-9)


def test_qr_reconstruction_and_pivot():
    A = np.arange(12).reshape(4, 3) + np.eye(4, 3)
    Q, R = linalg.modified_gram_schmidt(A)
    assert_allclose(Q @ R, A, atol=1e-12)
    assert_allclose(linalg.gaussian_elimination([[0, 1], [1, 2]], [1, 3]), [1, 1])
    assert linalg.conjugate_gradient(np.eye(3), np.zeros(3)).iterations == 0
    assert not linalg.conjugate_gradient(np.diag([1, 2, 3]), np.ones(3), max_iter=1).converged


def test_singular_rejections():
    for function in [linalg.gaussian_elimination, linalg.conjugate_gradient]:
        with pytest.raises(np.linalg.LinAlgError):
            function([[1, 1], [1, 1]], [1, 1])
    with pytest.raises(np.linalg.LinAlgError):
        linalg.modified_gram_schmidt(np.ones((4, 2)))


@pytest.mark.parametrize("method,tolerance", [("simpson", 1e-7), ("trapezoid", 2e-4)])
def test_quadrature(method, tolerance):
    expected = quad(np.sin, 0, np.pi)[0]
    assert abs(calculus.integrate(np.sin, 0, np.pi, 100, method) - expected) < tolerance
    assert abs(calculus.integrate(np.sin, np.pi, 0, 100, method) + expected) < tolerance


def test_bisection():
    assert abs(calculus.bisection(lambda x: x * x - 2, 0, 2) - np.sqrt(2)) < 1e-9
    assert calculus.bisection(lambda x: x, 0, 1) == 0
    with pytest.raises(RuntimeError):
        calculus.bisection(lambda x: x * x - 2, 0, 2, max_iter=1)


@pytest.mark.parametrize("method,ratio", [("euler", 1.8), ("rk4", 14)])
def test_ode_convergence_order(method, ratio):
    errors = []
    for steps in [10, 20]:
        grid = np.linspace(0, 1, steps + 1)
        result = calculus.solve_ode(lambda t, y: -y, [1.0], grid, method)
        errors.append(abs(result[-1, 0] - np.exp(-1)))
    assert errors[0] / errors[1] > ratio


def test_heat_analytic_and_stability():
    x = np.linspace(0, 1, 31)
    dx, dt, steps = x[1] - x[0], 0.0002, 200
    solution = calculus.heat_1d(np.sin(np.pi * x), dx, dt, steps)
    expected = np.exp(-(np.pi**2) * dt * steps) * np.sin(np.pi * x)
    assert_allclose(solution[-1], expected, atol=2e-4)
    assert (solution >= -1e-14).all()
    assert np.max(solution[-1]) < np.max(solution[0])
    with pytest.raises(ValueError):
        calculus.heat_1d(np.sin(np.pi * x), dx, 0.01, 2)


def test_statistics_analytic_and_reproducibility():
    rng = np.random.default_rng(13)
    x = 1e9 + rng.normal(size=1000)
    mean, variance = statistics.mean_variance(x)
    assert_allclose(mean, x.mean(), rtol=1e-14)
    assert_allclose(variance, x.var(ddof=1), rtol=1e-6)
    interval = statistics.normal_mean_interval([0] * 100, sigma=1)
    assert_allclose(interval, [-0.1959964, 0.1959964], atol=1e-7)
    a, samples = statistics.bootstrap_interval([1, 2, 3, 4], n_resamples=500, seed=12)
    b, repeated = statistics.bootstrap_interval([1, 2, 3, 4], n_resamples=500, seed=12)
    assert_allclose(a, b)
    assert_allclose(samples, repeated)
    assert a[0] <= 2.5 <= a[1]
    assert statistics.permutation_test(np.ones(10), np.ones(10)) == 1
    assert statistics.permutation_test(np.zeros(20), np.ones(20), n_resamples=200) <= 1 / 201


@pytest.mark.parametrize("method", ["gradient", "newton"])
def test_optimizer(method):
    A = np.diag([2.0, 6.0])
    result = optimization.minimize(
        lambda x: 0.5 * x @ A @ x, lambda x: A @ x, [4.0, -2.0], method=method, hess=lambda x: A
    )
    assert result.converged
    assert_allclose(result.x, [0, 0], atol=1e-7)
    assert (np.diff(result.history) <= 1e-12).all()


def test_optimizer_box_and_budget():
    def f(x):
        return np.sum((x - 3) ** 2)

    def g(x):
        return 2 * (x - 3)

    result = optimization.minimize(f, g, [0.0], bounds=[(0, 1)])
    assert result.converged
    assert_allclose(result.x, [1])
    result = optimization.minimize(f, g, [0.0], max_iter=1, learning_rate=0.01)
    assert not result.converged
    momentum = optimization.momentum_descent(f, g, [0.0], steps=300)
    assert momentum.fun < 1e-8
    assert not momentum.converged  # Fixed-budget method makes no convergence claim.


def test_graph_and_knapsack():
    graph = {"a": {"b": 2, "c": 6}, "b": {"c": 1}, "c": {}, "d": {}}
    distances, parents = discrete.dijkstra(graph, "a")
    assert distances["c"] == 3 and parents["c"] == "b"
    assert np.isinf(distances["d"])
    value, selected = discrete.knapsack([2, 3, 4, 5], [3, 4, 5, 8], 8)
    assert value == 12 and selected == [1, 3]
    assert discrete.knapsack([1, 2], [-1, -2], 4) == (0.0, [])


@pytest.mark.parametrize("seed", range(3))
def test_tsp_against_exhaustive(seed):
    points = np.random.default_rng(seed).normal(size=(7, 2))
    D = cdist(points, points)
    exact = min(discrete.tour_length(D, [0, *p]) for p in permutations(range(1, 7)))
    value, route = discrete.held_karp(D)
    assert_allclose(value, exact)
    assert_allclose(discrete.tour_length(D, route), value)
    heuristic, route, history = discrete.two_opt(D)
    assert heuristic >= exact - 1e-10
    assert (np.diff(history) <= 0).all()
    assert sorted(route) == list(range(7))


@pytest.mark.parametrize(
    "call",
    [
        lambda: numerics.quadratic_roots(0, 1, 1),
        lambda: numerics.quadratic_roots(1, 0, 1),
        lambda: numerics.finite_gradient(lambda x: 1, [0], h=0),
        lambda: calculus.bisection(lambda x: x * x + 1, -1, 1),
        lambda: calculus.integrate(np.sin, 0, 1, n=3),
        lambda: calculus.solve_ode(lambda t, y: -y, [1], [0, 0]),
        lambda: statistics.bootstrap_interval([1, 2], confidence=1),
        lambda: discrete.dijkstra({0: {1: -1}}, 0),
        lambda: discrete.knapsack([1.5], [2], 3),
        lambda: optimization.minimize(lambda x: 0, lambda x: x, [0], bounds=[(2, 1)]),
    ],
)
def test_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()
