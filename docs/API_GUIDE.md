# API guide

Install the package and import from `cml.<module>`. Public functions have
docstrings describing input conventions. Arrays are dense NumPy arrays. Random
methods accept `seed` and create local NumPy generators; they do not reset a
global RNG. Methods generally reject empty/nonfinite data and invalid domains.

## Results and models

| Family | Main API | Result |
|---|---|---|
| Linear solve | `gaussian_elimination(A,b)` | Solution vector |
| CG | `conjugate_gradient(A,b,tol,max_iter)` | x, residual history, converged, iterations |
| Quadrature | `integrate(f,a,b,n,method)` | Scalar integral |
| ODE | `solve_ode(f,y0,t,method)` | Array `(time,state)`; f returns a 1D derivative |
| Optimization | `minimize(f,grad,x0,...)` | x, fun, history, converged, iterations, reason |
| Bootstrap | `bootstrap_interval(x,statistic,...)` | Interval endpoints and bootstrap statistics |
| MCMC | `metropolis_hastings(log_density,x0,...)` | Samples `(draw,dimension)` and post-burn acceptance rate |
| Supervised models | `Model(...).fit(X,y).predict(X_new)` | Predictions; classifiers also expose predict_proba |
| PCA | `PCA(k).fit(X)` | transform, inverse_transform, variance attributes |
| Clustering | `KMeans(k).fit(X)` | labels_, cluster_centers_, inertia_, history_, predict |
| Scalar mixture | `GaussianMixture1D(k).fit(x)` | Component parameters and predict_proba |
| GP | `GaussianProcess(...).fit(X,y)` | predict; return_cov optionally adds latent covariance |
| Kalman | `kalman_filter(z,F,H,Q,R,x0,P0)` | State means and covariance sequence |
| Planning | `value_iteration(P,R,gamma)` | Values, greedy policy, residuals, converged |
| Bandit | `bernoulli_bandit(probabilities,...)` | Actions, rewards, cumulative pseudo_regret |
| Autodiff | `Value(...); expression.backward()` | Scalar values with accumulated `.grad` |

`fit` returns the estimator. `Standardizer` and PCA also provide `fit_transform`.
Most custom estimators intentionally do not implement sklearn's full cloning,
parameter-inspection, or persistence protocols. Chapter 18 independently checks a training-fold calculation with a sklearn pipeline.

## Minimal examples

```python
import numpy as np
from cml.optimization import minimize

result = minimize(lambda x: np.sum((x - 2)**2),
                  lambda x: 2*(x - 2), [0., 0.])
assert result.converged
print(result.x, result.reason)
```

```python
from cml.bayes import metropolis_hastings, effective_sample_size

chain = metropolis_hastings(lambda x: -0.5*(x @ x), [0.], seed=42)
print(chain.acceptance_rate, effective_sample_size(chain.samples[:, 0]))
```

```python
from cml.experiments import tracking

report = tracking(seed=42)
print(report['raw_rmse'], report['filtered_rmse'])
```

## Reproducibility commands

Run `python scripts/execute_notebooks.py` for independent Jupyter kernels.
On a host that cannot create sockets, use
`python scripts/execute_notebooks.py --engine process`. This starts one clean
Python/IPython subprocess per notebook and saves rich outputs. For the process
engine the timeout is per notebook; for nbclient it is per cell.

Use `--in-place` to update source notebook outputs and `--pattern '08_*.ipynb'`
to select a chapter. Each invocation creates a report for its selected set;
execute the full set to produce a complete validation record. The notebook
generator clears outputs; run execution again before exporting the HTML book.

## Construction labs and investigations

```python
import numpy as np
from cml.linalg import modified_gram_schmidt, conjugate_gradient

A = np.vstack([np.ones(4), 1e-8*np.eye(4)])
Q, R = modified_gram_schmidt(A, reorthogonalize=True)
print(np.linalg.norm(Q.T @ Q - np.eye(4)), np.linalg.norm(A - Q @ R))

H = np.diag([.01, 1., 100.])
solve = conjugate_gradient(H, [1., 2., 3.], preconditioner="jacobi")
assert solve.converged and solve.iterations == 1
```

`conjugate_gradient` stores Euclidean recursive residual norms, including the initial norm. Its convergence flag checks the final true residual against `tol * max(1, norm(b))`. The dense validation and matrix-vector products make this a teaching-scale solver. `binary_logit_loss_gradient(logits, targets)` in `cml.numerics` returns a mean loss and one derivative per input logit. Both inputs are one-dimensional and have equal length.

```python
import numpy as np
from cml.inverse import decay_curve, decay_sensitivity, fit_decay
from cml.experiments import parameter_estimation, classification

time = np.linspace(0, 4, 21)
values = decay_curve(time, [1.4, .65, .18])
fit = fit_decay(time, values, sigma=.04, fit_offset=True)
print(fit["parameters"], np.sqrt(np.diag(fit["covariance"])))
assert decay_sensitivity(time, fit["parameters"]).shape == (21, 3)

case = parameter_estimation(42)
print(case["estimated_rate"])  # known-start anchor
print(case["joint"]["scenarios"]["modeled_offset"]["test_rmse"])
print(classification(42)["selection"]["cv_brier"])
```

The parameter order is initial amplitude, rate, then optional additive sensor offset. The underlying state starts at time zero. Numerical forward solves subdivide **each supplied time interval**. Use the full observation grid when predicting with Euler or RK4 and slice the result afterward. `fit_decay` delegates optimization to SciPy and estimates local covariance by SVD of the weighted Jacobian at an interior full-rank fit. Its residuals use observed minus fitted values in measurement units.

`classification_split(seed)` in `cml.experiments` returns training features, training labels, test features and test labels. `select_classifier(X, y, query)` chooses on training-fold Brier loss and returns the choice, fold-pooled scores, and refitted query probabilities. `classifier_replications` and `cml.inverse.decay_replications` repeat complete experiments. The functions in `cml.studies` return individual condition records used directly by the chapters and profile runner. [Experiment guide](EXPERIMENTS.md)
