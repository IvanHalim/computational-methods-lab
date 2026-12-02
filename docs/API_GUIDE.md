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
| Clustering | `KMeans(k).fit(X)` | labels_, centers, inertia, history, predict |
| Scalar mixture | `GaussianMixture1D(k).fit(x)` | Component parameters and predict_proba |
| GP | `GaussianProcess(...).fit(X,y)` | predict; return_cov optionally adds latent covariance |
| Kalman | `kalman_filter(z,F,H,Q,R,x0,P0)` | State means and covariance sequence |
| Planning | `value_iteration(P,R,gamma)` | Values, greedy policy, residuals, converged |
| Bandit | `bernoulli_bandit(probabilities,...)` | Actions, rewards, cumulative pseudo_regret |
| Autodiff | `Value(...); expression.backward()` | Scalar values with accumulated `.grad` |

`fit` returns the estimator. `Standardizer` and PCA also provide `fit_transform`.
Most custom estimators intentionally do not implement sklearn's full cloning,
parameter-inspection, or persistence protocols. For sklearn cross-validation,
use the reference pipelines shown in notebook 18.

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
