"""Regressions and independent analytic anchors for the construction laboratories."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm
from scipy.special import expit

from cml import inverse, linalg, neural, numerics, optimization
from cml.experiments import classification_split, select_classifier


@pytest.mark.parametrize("reorthogonalize", [False, True])
def test_mgs_second_pass_bookkeeping_and_rank(reorthogonalize):
    x = np.arange(9.0, dtype=float)
    A = np.column_stack([np.ones_like(x), 1 + 1e-8 * x, x**2])
    Q, R = linalg.modified_gram_schmidt(A, reorthogonalize=reorthogonalize)
    assert_allclose(Q @ R, A, atol=2e-14)
    assert_allclose(R, np.triu(R), atol=0)
    if reorthogonalize:
        assert_allclose(Q.T @ Q, np.eye(3), atol=1e-14)
        # Same span as the well-conditioned basis for quadratic polynomials.
        ref, _ = np.linalg.qr(np.column_stack([np.ones_like(x), x, x**2]))
        assert_allclose(Q @ Q.T, ref @ ref.T, atol=2e-8)
    with pytest.raises(np.linalg.LinAlgError):
        linalg.modified_gram_schmidt(np.column_stack([x, x]), reorthogonalize=reorthogonalize)


def test_jacobi_solves_diagonal_in_one_update():
    A = np.diag([1e-4, 0.3, 17.0, 2e3])
    expected = np.array([-3.0, 0.5, 2.0, -1.0])
    b = A @ expected
    result = linalg.conjugate_gradient(A, b, max_iter=1, preconditioner="jacobi")
    assert result.converged and result.iterations == 1
    assert_allclose(result.x, expected)
    zero = linalg.conjugate_gradient(A, 0 * b, preconditioner="jacobi")
    assert zero.converged and zero.iterations == 0


@pytest.mark.parametrize("scale", [1e-15, 1.0, 1e15])
def test_cg_symmetry_is_scale_invariant(scale):
    A = scale * np.array([[2.0, 9.0], [0.0, 2.0]])
    with pytest.raises(ValueError, match="symmetric"):
        linalg.conjugate_gradient(A, [1.0, 1.0])


@pytest.mark.parametrize("bounds", [None, [(0.0, 2e20)]])
def test_small_interior_gradient_at_large_coordinate(bounds):
    fit = optimization.minimize(lambda x: x[0], lambda x: np.ones_like(x), [1e20], bounds=bounds)
    assert not fit.converged
    assert fit.reason == "line search stalled"


def test_correct_class_tail_survives_rounding():
    z = np.array([40.0, -40.0])
    y = np.array([1.0, 0.0])
    loss, gradient = numerics.binary_logit_loss_gradient(z, y)
    assert_allclose(loss, np.log1p(np.exp(-40.0)), atol=0, rtol=1e-14)
    assert_allclose(gradient, [-expit(-40.0) / 2, expit(-40.0) / 2], atol=0, rtol=1e-14)


def test_mlp_rejects_broadcast_label_matrix():
    parameters = (np.ones((1, 2)), np.zeros(2), np.ones(2), np.array(0.0))
    with pytest.raises(ValueError, match="vectors"):
        neural.mlp_loss_gradient(parameters, np.ones((2, 1)), [[1], [0]])


@pytest.mark.parametrize(
    "method,substeps,tolerance", [("exact", 1, 1e-14), ("rk4", 8, 1e-6), ("euler", 64, 2e-14)]
)
def test_off_grid_decay_starts_at_zero(method, substeps, tolerance):
    times = np.array([0.2, 0.7, 1.8])
    # Independent affine-state system including a constant sensor offset.
    operator = np.array([[-0.6, 0.6 * 0.25], [0.0, 0.0]])
    expected = [(expm(t * operator) @ [1.75, 1.0])[0] for t in times]
    if method == "euler":
        # Exact discrete solution on these unequal observation intervals.
        h = np.diff(np.r_[0.0, times]) / substeps
        expected = 0.25 + 1.5 * np.cumprod((1 - 0.6 * h) ** substeps)
    assert_allclose(
        inverse.decay_curve(times, [1.5, 0.6, 0.25], method=method, substeps=substeps),
        expected,
        rtol=0,
        atol=tolerance,
    )


def test_decay_fit_scale_and_identifiability():
    t = np.linspace(0, 4, 25)
    truth = [1.1, 0.8, 0.12]
    y = 1.1 * np.exp(-0.8 * t) + 0.12
    fit = inverse.fit_decay(t, y, 0.03, fit_offset=True)
    noisy_scale = inverse.fit_decay(t, y, 0.06, fit_offset=True)
    assert_allclose(fit["parameters"], truth, atol=1e-10)
    assert_allclose(noisy_scale["parameters"], truth, atol=1e-10)
    assert_allclose(noisy_scale["covariance"], 4 * fit["covariance"], rtol=1e-7)
    derivative = numerics.finite_gradient(lambda p: inverse.decay_curve([t[7]], p)[0], truth)
    assert_allclose(inverse.decay_sensitivity(t, truth)[7], derivative, atol=1e-9)
    with pytest.raises(ValueError):
        inverse.fit_decay([0.0, 0.0, 0.0], y[:3], 0.03, fit_offset=True)


def test_euler_inverse_has_analytic_discrete_rate():
    t = np.linspace(0.0, 3.0, 16)
    truth = 1.3 * np.exp(-0.7 * t)
    fit = inverse.fit_decay(t, truth, 0.04, method="euler", substeps=2)
    h = (t[1] - t[0]) / 2
    assert_allclose(fit["parameters"], [1.3, -np.expm1(-0.7 * h) / h], atol=1e-9)


def test_classifier_selection_cannot_use_query_distribution():
    X, y, query, _ = classification_split(17)
    chosen = select_classifier(X, y, query[:8])
    extreme = select_classifier(X, y, np.vstack([query[:8], np.full((1, 4), 1e3)]))
    assert chosen["selected"] == extreme["selected"]
    assert chosen["cv_brier"] == extreme["cv_brier"]
    assert_allclose(chosen["probability"], extreme["probability"][:8], atol=1e-14)
    assert all(0 <= score <= 1 for score in chosen["cv_brier"].values())
