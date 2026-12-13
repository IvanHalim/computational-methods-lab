"""Small controlled numerical experiments. Work counts are independent of host speed."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ._validation import integer
from .bayes import effective_sample_size, metropolis_hastings
from .calculus import integrate, solve_ode
from .linalg import conjugate_gradient, gaussian_elimination, modified_gram_schmidt
from .numerics import finite_gradient
from .optimization import minimize
from .stochastic import monte_carlo_integral
from .unsupervised import KMeans


def conditioning_study():
    """A fixed relative change in b across a family approaching rank deficiency."""
    rows = []
    reference = np.ones(2)
    for delta in (1.0, 1e-3, 1e-6, 1e-9):
        A = np.array([[1.0, 1.0], [1.0, 1.0 + delta]])
        b = A @ reference
        changed = b + 1e-10 * np.linalg.norm(b) * np.array([1.0, -1.0]) / np.sqrt(2)
        x = gaussian_elimination(A, changed)
        rows.append(
            {
                "delta": delta,
                "condition": np.linalg.cond(A),
                "input_change": np.linalg.norm(changed - b) / np.linalg.norm(b),
                "relative_residual": np.linalg.norm(A @ x - changed) / np.linalg.norm(changed),
                "relative_solution_change": np.linalg.norm(x - reference)
                / np.linalg.norm(reference),
            }
        )
    return rows


def orthogonality_study():
    """Läuchli matrices share one large coordinate between nearly parallel columns."""
    rows = []
    for delta in (1e-2, 1e-5, 1e-8, 1e-11):
        A = np.vstack([np.ones(6), delta * np.eye(6)])
        for name, (Q, R) in [
            ("MGS", modified_gram_schmidt(A)),
            ("MGS twice", modified_gram_schmidt(A, reorthogonalize=True)),
            ("Householder", np.linalg.qr(A)),
        ]:
            rows.append(
                {
                    "delta": delta,
                    "method": name,
                    "condition": np.linalg.cond(A),
                    "orthogonality": np.linalg.norm(Q.T @ Q - np.eye(6), 2),
                    "reconstruction": np.linalg.norm(Q @ R - A) / np.linalg.norm(A),
                }
            )
    return rows


def mesh_study():
    """Smooth scalar problems with known answers and explicit evaluation counts."""
    rows = []
    for n in (4, 8, 16, 32, 64):
        time = np.linspace(0.0, 1.0, n + 1)
        for method in ("euler", "rk4"):
            y = solve_ode(lambda t, state: -state, [1.0], time, method)
            rows.append(
                {
                    "method": method,
                    "h": 1 / n,
                    "evaluations": n * (4 if method == "rk4" else 1),
                    "error": abs(y[-1, 0] - np.exp(-1.0)),
                }
            )
        for method in ("trapezoid", "simpson"):
            value = integrate(np.exp, 0, 1, n, method)
            rows.append(
                {
                    "method": method,
                    "h": 1 / n,
                    "evaluations": n + 1,
                    "error": abs(value - np.expm1(1.0)),
                }
            )
    return rows


def difference_study():
    """Central differentiation of exp at one on a float64 decade grid."""
    rows = []
    for h in np.logspace(-16, -1, 16):
        derivative = finite_gradient(lambda x: np.exp(x[0]), [1.0], h)[0]
        rows.append(
            {
                "h": h,
                "error": abs(derivative - np.e),
                "leading_truncation": np.e * h * h / 6,
                "roundoff_scale": np.finfo(float).eps * np.e / h,
            }
        )
    return rows


def scaling_study():
    """Coordinate scaling in Armijo descent and diagonal preconditioning in CG."""
    rows = []
    for curvature in (1.0, 32.0, 1000.0, 1024.0):
        H = np.diag([1.0, curvature])
        scale = np.sqrt(H.diagonal())
        for name, units in [("original", np.ones(2)), ("rescaled", scale)]:
            # z = units * x. Use the same physical start and report physical gradient.
            calls = 0

            def objective(z):
                nonlocal calls
                calls += 1
                x = z / units
                return 0.5 * x @ H @ x

            result = minimize(
                objective, lambda z: (H @ (z / units)) / units, units.copy(), tol=1e-8, max_iter=200
            )
            rows.append(
                {
                    "coordinates": name,
                    "curvature": curvature,
                    "f_calls": calls,
                    "iterations": result.iterations,
                    "objective": result.fun,
                    "physical_gradient": np.linalg.norm(H @ (result.x / units), np.inf),
                    "reason": result.reason,
                }
            )
    size = 24
    scale = np.geomspace(1.0, 100.0, size)
    base = 2.5 * np.eye(size) - np.eye(size, k=1) - np.eye(size, k=-1)
    A = scale[:, None] * base * scale
    b = A @ np.ones(size)
    cg = []
    for preconditioner in (None, "jacobi"):
        result = conjugate_gradient(A, b, preconditioner=preconditioner, tol=1e-11)
        cg.append(
            {
                "preconditioner": preconditioner,
                "iterations": result.iterations,
                "converged": result.converged,
                "relative_residual": np.linalg.norm(b - A @ result.x) / np.linalg.norm(b),
                "solution_error": np.linalg.norm(result.x - 1) / np.sqrt(size),
            }
        )
    return {
        "descent": rows,
        "cg": cg,
        "condition_original": np.linalg.cond(A),
        "condition_jacobi": np.linalg.cond(base),
    }


def monte_carlo_study(seed=42, repeats=32):
    """Empirical RMSE and reported SE at equal integrand evaluation budgets."""
    integer(repeats, "repeats", 2)
    streams = np.random.SeedSequence(seed)
    rows = []
    for name, f, truth in [
        ("exp", np.exp, np.expm1(1.0)),
        ("symmetric", lambda x: (x - 0.5) ** 2, 1 / 12),
    ]:
        for budget in (128, 512, 2048):
            for paired in (False, True):
                units = budget // 2 if paired else budget
                draws = np.array(
                    [
                        monte_carlo_integral(f, 0.0, 1.0, n=units, seed=s, antithetic=paired)
                        for s in streams.spawn(repeats)
                    ]
                )
                rows.append(
                    {
                        "integrand": name,
                        "paired": paired,
                        "evaluations": budget,
                        "units": units,
                        "repeats": repeats,
                        "rmse": np.sqrt(np.mean((draws[:, 0] - truth) ** 2)),
                        "between_run_sd": draws[:, 0].std(ddof=1),
                        "mean_se": draws[:, 1].mean(),
                    }
                )
    return rows


def mixing_study(seed=42, repeats=4, draws=1800):
    """Isotropic MH in physical or whitened coordinates, for the same Gaussian target."""
    integer(repeats, "repeats", 2)
    integer(draws, "draws", 20)
    streams = np.random.SeedSequence(seed)
    rows = []
    for rho in (0.0, 0.95):
        factor = np.linalg.cholesky([[1.0, rho], [rho, 1.0]])
        settings = [("physical", s) for s in (0.15, 1.0, 3.0)]
        if rho:
            settings.append(("whitened", 1.0))
        for coords, scale in settings:
            if coords == "whitened":

                def log_density(z):
                    return -0.5 * (z @ z)
            else:

                def log_density(z):
                    return -0.5 * (z[0] ** 2 + (z[1] - rho * z[0]) ** 2 / (1 - rho**2))

            means, acceptance, ess = [], [], []
            for j, child in enumerate(streams.spawn(repeats)):
                start = np.full(2, 2.0 * (-1) ** j)
                if coords == "whitened":
                    start = np.linalg.solve(factor, start)
                chain = metropolis_hastings(log_density, start, draws, 300, scale, child)
                physical = chain.samples @ factor.T if coords == "whitened" else chain.samples
                # Long-axis coordinate, standardized to target variance one.
                coordinate = physical.sum(axis=1) / np.sqrt(2 * (1 + rho))
                means.append(coordinate.mean())
                acceptance.append(chain.acceptance_rate)
                if np.ptp(coordinate) > 0:
                    ess.append(effective_sample_size(coordinate, min(draws - 1, 200)))
            rows.append(
                {
                    "rho": rho,
                    "coordinates": coords,
                    "scale": scale,
                    "draws": draws,
                    "burn_in": 300,
                    "chains": repeats,
                    "means": means,
                    "mean_rmse": np.sqrt(np.mean(np.square(means))),
                    "mean_acceptance": np.mean(acceptance),
                    "constant_chains": repeats - len(ess),
                    "median_ess": np.median(ess) if ess else None,
                }
            )
    return rows


def clustering_study(seed=42, datasets=6, starts=5):
    """Separate initialization spread within a dataset from variation across datasets."""
    integer(datasets, "datasets", 2)
    integer(starts, "starts", 2)
    streams = np.random.SeedSequence(seed)
    labels = np.repeat(np.arange(3), [100, 80, 25])
    centers = np.array([[-3.0, 0.0], [0.0, 0.0], [3.0, 0.0]])
    rows = []
    for sd in (0.4, 1.4):
        for i, child in enumerate(streams.spawn(datasets)):
            data_seed, init_seed = child.spawn(2)
            X = centers[labels] + np.random.default_rng(data_seed).normal(0, sd, (len(labels), 2))
            fits = [KMeans(3, n_init=1, seed=s).fit(X) for s in init_seed.spawn(starts)]
            inertia = np.array([model.inertia_ for model in fits])
            scores = []
            for model in fits:
                counts = np.zeros((3, 3), dtype=int)
                np.add.at(counts, (labels, model.labels_), 1)
                a, b = linear_sum_assignment(-counts)
                scores.append(counts[a, b].sum() / len(labels))
            best = inertia.argmin()
            rows.append(
                {
                    "sd": sd,
                    "dataset": i,
                    "starts": starts,
                    "first_accuracy": scores[0],
                    "best_accuracy": scores[best],
                    "first_inertia": inertia[0],
                    "best_inertia": inertia[best],
                    "inertia_range": np.ptp(inertia),
                    "iterations_all_starts": sum(m.n_iter_ for m in fits),
                }
            )
    return rows
