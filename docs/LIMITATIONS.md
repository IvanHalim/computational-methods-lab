# Assumptions and limitations

## Numerical computation

- Float64 arithmetic is used. Finiteness checks do not make arbitrary extreme
  magnitudes safe; underflow and overflow remain possible.
- Gaussian elimination rejects numerically singular systems using a scaled
  pivot tolerance. Modified Gram–Schmidt defaults to one pass. A second pass can restore orthogonality for numerically full-rank inputs. Both modes reject columns below the same numerical rank threshold.
- CG checks symmetry relative to the matrix norm, then checks positive definiteness with dense Cholesky. Optional Jacobi preconditioning addresses diagonal scaling. Dense storage and the initial cubic factorization limit its use on large problems.
- Quadrature assumes finite bounds. Simpson requires an even subinterval count.
- ODE integration is fixed-step without error control, stiffness detection, or
  events. Heat integration is 1D explicit FTCS with zero Dirichlet endpoints.
- Newton uses a Hessian-derived step when it is descending, otherwise steepest
  descent. Convergence flags indicate a local numerical criterion, not global
  optimality. Momentum reports a fixed budget, not convergence.
- Held–Karp is capped at 16 nodes. Knapsack requires positive integer weights.
  Two-opt can stop at a poor local optimum.

## Statistics and stochastic models

- Standard confidence intervals, bootstrap, and permutation tests assume the
  stated independence/exchangeability conditions. Permutation tests are not
  general tests of equal means under arbitrary unequal distributions.
- The percentile bootstrap has no BCa correction. It is not designed for
  dependent series, heavy-tail pathologies, or reliable extreme quantiles.
- MH supports symmetric Gaussian random walks only. Starting in finite support
  is required. Gaussian Gibbs and bounded scalar slice sampling are specialized.
- The single-chain ESS estimate truncates autocorrelation and caps ESS at n;
  it is conservative for negatively correlated draws and can miss long lags.
  No multi-chain R-hat or proof of convergence is provided.
- Rejection envelopes must be justified by the caller, not inferred from a grid.
- Variational inference is the analytic reverse-KL Gaussian mean-field solution,
  not a generic optimization engine.
- Queue simulations start empty. Warmup reduces but cannot certify removal of
  transient bias. Close to saturation, much longer runs may be necessary.
- Seeded experiments are repeatable on the tested stack; different library
  versions, BLAS libraries, and platforms can change floating-point results.

## Learning and decisions

- Estimators use finite dense arrays and numeric labels. Custom logistic
  regression and the MLP require both classes encoded as 0 and 1.
- Exhaustive tree/stump splitting and pairwise kNN arrays do not scale well.
  Trees have no pruning, missing-value policy, or categorical split machinery.
- K-means uses a local objective; empty centers are retained. Mixture EM is
  scalar, quantile-initialized, and can reach local solutions.
- GP priors have zero mean and fixed RBF parameters unless the notebook
  explicitly optimizes them. Jitter and observation noise have different roles.
  Pointwise model-conditional intervals are not general calibration guarantees.
- AR fits do not constrain stationarity. The Kalman model is linear Gaussian;
  only fully missing observation rows are supported. x0 precedes the first
  prediction step.
- MDPs are finite and discounted with gamma < 1. Q-learning samples a supplied
  generative model with random state resets, not a live episodic environment.
- Bandits are stationary Bernoulli models. Same seed numbers across methods do
  not create paired potential-outcome experiments.
- The scalar autodiff engine supports only its documented operators and first
  derivatives. The MLP is one hidden layer, binary, and full-batch with no
  regularization or early stopping.
- Predictive associations, clusters, and anomalies do not establish causality,
  intent, or harmful conduct. Synthetic experiments isolate mechanisms; the
  small Iris example does not validate deployment generalization.

## The flagship experiments

- Decay uncertainty uses an interior local linearization, a known measurement variance and IID Gaussian observations. Structural identifiability at distinct times can coexist with very weak information over a short window. Intervals are marginal and the future bands are pointwise. A longer series with drift or correlated sensor errors needs a different likelihood and forecast evaluation.
- The classifier study prespecifies the interaction using knowledge of a synthetic generator. Its four training folds select between two representations. Conditional test bootstraps and complete new datasets quantify different sources of variability. Neither protocol measures performance under distribution shift.
- Evaluation counts quantify the experimental budget. Runtime also depends on the cost of a function evaluation, memory access, and numerical libraries. Conditioning and asymptotic order bound or describe behavior under specific assumptions.

## Validation environment

See the [validation record](../VALIDATION_REPORT.md) for the Python, operating system, notebook engine, browser and installation checks exercised in this revision.
