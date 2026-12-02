import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.datasets import make_blobs, make_moons
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import GaussianNB as ReferenceNB
from sklearn.decomposition import PCA as ReferencePCA
from sklearn.kernel_ridge import KernelRidge as ReferenceKR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.metrics import adjusted_rand_score
from cml import supervised, unsupervised, kernels, neural
from cml.numerics import finite_gradient


def test_standardizer_train_only():
    scaler = supervised.Standardizer().fit([[0, 7], [2, 7]])
    assert_allclose(scaler.transform([[10, 7]]), [[9, 0]])
    assert_allclose(scaler.mean_, [1, 7])


@pytest.mark.parametrize("alpha", [0, 0.1, 10])
def test_ridge_against_reference(alpha):
    rng = np.random.default_rng(42)
    X, y = rng.normal(size=(60, 4)), rng.normal(size=60)
    own = supervised.LinearRegression(alpha).fit(X, y)
    ref = Ridge(alpha=alpha).fit(X, y)
    assert_allclose(own.predict(X), ref.predict(X), atol=1e-10)


def test_logistic_gradient_and_extremes():
    rng = np.random.default_rng(9)
    X = np.column_stack([np.ones(30), rng.normal(size=(30, 3))])
    y, w = rng.integers(2, size=30), rng.normal(size=4)

    def loss(z):
        return supervised.logistic_loss_gradient(z, X, y, 0.2)[0]

    g = supervised.logistic_loss_gradient(w, X, y, 0.2)[1]
    assert_allclose(g, finite_gradient(loss, w), atol=1e-8)
    assert np.isfinite(supervised.logistic_loss_gradient(w * 1e5, X, y)[0])


def test_classification_models():
    X, y = make_blobs(n_samples=100, centers=[[-3, -3], [3, 3]], cluster_std=0.6, random_state=10)
    for model in [
        supervised.LogisticRegression(),
        supervised.KNNClassifier(),
        supervised.GaussianNB(),
        supervised.DecisionTreeClassifier(),
    ]:
        model.fit(X, y)
        assert np.mean(model.predict(X) == y) > 0.99
        assert_allclose(model.predict_proba(X).sum(axis=1), 1, atol=1e-12)


def test_naive_bayes_priors_and_reference():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 3))
    y = np.r_[np.zeros(60), np.ones(30)]
    own = supervised.GaussianNB(1e-9).fit(X, y)
    ref = ReferenceNB(var_smoothing=0).fit(X, y)
    assert_allclose(own.predict_proba(X), ref.predict_proba(X), atol=1e-8)
    constant = supervised.GaussianNB().fit(np.ones((6, 2)), [0, 0, 0, 0, 1, 1])
    assert_allclose(constant.predict_proba([[1, 1]]), [[2 / 3, 1 / 3]])


def test_tree_leaf_constraint_and_boosting():
    X = np.linspace(-2, 2, 60)[:, None]
    y = (X[:, 0] > 0).astype(int)
    stump = supervised.DecisionTreeClassifier(max_depth=0).fit(X, y)
    assert_allclose(stump.predict_proba([[0]]), [[0.5, 0.5]])
    boosting = supervised.GradientBoostingRegressor(n_estimators=60).fit(X, np.sin(X[:, 0]))
    assert boosting.loss_history_[-1] < 0.02
    assert (np.diff(boosting.loss_history_) <= 1e-12).all()
    assert_allclose(
        np.mean((boosting.predict(X) - np.sin(X[:, 0])) ** 2), boosting.loss_history_[-1]
    )


def test_pca_subspace_and_reconstruction():
    X = np.random.default_rng(7).normal(size=(50, 4)) * [4, 2, 1, 0.1]
    own = unsupervised.PCA(2).fit(X)
    ref = ReferencePCA(2).fit(X)
    assert_allclose(
        own.components_.T @ own.components_, ref.components_.T @ ref.components_, atol=1e-10
    )
    assert_allclose(own.explained_variance_ratio_, ref.explained_variance_ratio_)
    errors = []
    for k in range(1, 5):
        model = unsupervised.PCA(k).fit(X)
        errors.append(np.linalg.norm(model.inverse_transform(model.transform(X)) - X))
    assert (np.diff(errors) <= 0).all()
    assert errors[-1] < 1e-12


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_kmeans(seed):
    X, y = make_blobs(
        n_samples=120, centers=[[-5, 0], [0, 5], [5, 0]], cluster_std=0.4, random_state=seed
    )
    model = unsupervised.KMeans(3, seed=seed).fit(X)
    assert adjusted_rand_score(y, model.labels_) == 1
    assert_allclose(model.predict(X), model.labels_)
    assert (np.diff(model.history_) <= 1e-9).all()
    assert model.converged_


def test_em_likelihood_and_moments():
    rng = np.random.default_rng(10)
    x = np.r_[rng.normal(-3, 0.5, 300), rng.normal(3, 0.7, 300)]
    model = unsupervised.GaussianMixture1D().fit(x)
    assert (np.diff(model.log_likelihood_history_) >= -1e-7).all()
    assert_allclose(np.sort(model.means_), [-3, 3], atol=0.1)
    assert_allclose(model.predict_proba(x).sum(axis=1), 1)


def test_gp_reference_psd_and_noise():
    X, y = np.array([-1, 0, 0, 1.0])[:, None], np.array([1, 0, 0.1, 1.0])
    query = np.linspace(-2, 2, 31)[:, None]
    own = kernels.GaussianProcess(length_scale=0.7, variance=1.3, noise_variance=0.05).fit(X, y)
    ref = GaussianProcessRegressor(
        kernel=ConstantKernel(1.3) * RBF(0.7), alpha=0.05 + 1e-10, optimizer=None
    ).fit(X, y)
    mean, cov = own.predict(query, return_cov=True)
    ref_mean, ref_cov = ref.predict(query, return_cov=True)
    assert_allclose(mean, ref_mean, atol=1e-10)
    assert_allclose(cov, ref_cov, atol=1e-10)
    assert np.linalg.eigvalsh(cov).min() > -1e-10
    _, noisy = own.predict(query, return_cov=True, observation_noise=True)
    assert_allclose(noisy - cov, 0.05 * np.eye(len(query)), atol=1e-12)


def test_kernel_ridge_and_ei():
    X, y = np.linspace(-2, 2, 20)[:, None], np.sin(np.linspace(-2, 2, 20))
    own = kernels.KernelRidge(0.3, 0.8).fit(X, y)
    ref = ReferenceKR(alpha=0.3, kernel="rbf", gamma=1 / (2 * 0.8**2)).fit(X, y)
    assert_allclose(own.predict(X), ref.predict(X), atol=1e-10)
    assert_allclose(kernels.expected_improvement([0, 2], [0, 0], 1), [1, 0])
    ei = kernels.expected_improvement([0, 0], [0.1, 1], 0)
    assert ei[1] > ei[0] > 0


def test_autodiff_shared_nodes_and_repeat():
    x, y = neural.Value(0.7), neural.Value(-0.2)
    shared = x * y
    out = (shared + shared + x**2).tanh() + x.exp() + (y + 2).log()
    out.backward()
    expected = finite_gradient(
        lambda z: np.tanh(2 * z[0] * z[1] + z[0] ** 2) + np.exp(z[0]) + np.log(z[1] + 2),
        [0.7, -0.2],
    )
    assert_allclose([x.grad, y.grad], expected, atol=1e-8)
    out.backward()
    assert_allclose([x.grad, y.grad], expected, atol=1e-8)
    z = neural.Value(3)
    ((2 / z) - z).backward()
    assert z.grad == pytest.approx(-2 / 9 - 1)


def test_all_mlp_parameters_gradient():
    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(6, 2)), np.array([0, 1, 0, 1, 0, 1])
    parameters = (rng.normal(size=(2, 3)), rng.normal(size=3), rng.normal(size=3), np.array(0.1))
    flat = np.concatenate([p.ravel() for p in parameters])

    def unpack(z):
        return z[:6].reshape(2, 3), z[6:9], z[9:12], z[12]

    numerical = finite_gradient(lambda z: neural.mlp_loss_gradient(unpack(z), X, y)[0], flat)
    _, gradients = neural.mlp_loss_gradient(parameters, X, y)
    assert_allclose(np.concatenate([g.ravel() for g in gradients]), numerical, atol=1e-8)


def test_mlp_nonlinearity():
    X, y = make_moons(160, noise=0.08, random_state=5)
    model = neural.MLPClassifier(hidden=12, steps=2500, seed=5).fit(X, y)
    assert (model.predict(X) == y).mean() > 0.94
    assert model.loss_history_[-1] < model.loss_history_[0] / 3


@pytest.mark.parametrize(
    "model",
    [
        supervised.LinearRegression(),
        supervised.LogisticRegression(),
        supervised.KNNClassifier(),
        supervised.GaussianNB(),
        supervised.DecisionTreeClassifier(),
        supervised.GradientBoostingRegressor(),
        unsupervised.KMeans(),
        kernels.GaussianProcess(),
        kernels.KernelRidge(),
        neural.MLPClassifier(),
    ],
)
def test_unfitted_predictions_fail(model):
    with pytest.raises(ValueError):
        model.predict([[0, 1]])


@pytest.mark.parametrize(
    "call",
    [
        lambda: supervised.LogisticRegression().fit([[0], [1]], [1, 1]),
        lambda: supervised.KNNClassifier(3).fit([[0], [1]], [0, 1]),
        lambda: supervised.Standardizer().fit([[np.nan]]),
        lambda: unsupervised.KMeans(2).fit([[0], [0]]),
        lambda: unsupervised.PCA(3).fit([[1, 2], [2, 3]]),
        lambda: kernels.GaussianProcess(noise_variance=-1),
        lambda: kernels.expected_improvement([1], [-1], 0),
    ],
)
def test_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()
