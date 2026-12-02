# Coverage and implementation depth

Every numbered area has an executable notebook with checks. **Custom** means
the algorithm's control flow and updates are implemented in this repository;
it can still use NumPy arithmetic and SciPy distribution primitives.
**Primitive** means a named numerical kernel is delegated to NumPy/SciPy.
**Reference** means the chapter teaches and exercises an external estimator or
solver without claiming its implementation as original project code.

| Area | Custom implementations | Primitives / reference examples | Verification |
|---|---|---|---|
| 01 Numerical foundations | Kahan summation, stable real quadratic roots, relative error, finite differences | Float64 limits, Hilbert matrices, condition numbers | fsum, root identities, analytic gradients |
| 02 Linear algebra | Partial-pivot Gaussian elimination, modified Gram–Schmidt, conjugate gradient | LU, Cholesky, symmetric eigendecomposition, SVD, least squares | Reconstruction, orthogonality, residuals, NumPy solves |
| 03 Calculus/dynamics | Bisection, trapezoid/Simpson quadrature, Euler/RK4, explicit 1D heat equation | Analytic benchmark solutions | Convergence order, exact integrals, heat solution, stability rejection |
| 04 Statistics | Welford moments, known-sigma interval, percentile bootstrap, permutation test | Normal/binomial distributions and quantiles | Exact formulas, coverage experiment, reproducibility |
| 05 Optimization | Armijo gradient/Newton descent, box projection, heavy-ball momentum | SciPy BFGS | Quadratic minima, objective descent, constraint stationarity |
| 06 Discrete methods | Dijkstra, 0/1 knapsack, Held–Karp TSP, two-opt | Linear assignment | Exhaustive small tours, feasibility, known optima |
| 07 Simulation | Monte Carlo integration, antithetic pairing, finite Markov simulation, Brownian paths, M/M/1 event simulation | Linear solve for stationary distribution | Known moments, stationary identities, queue theory |
| 08 Bayesian inference | Beta-binomial update, uniform-envelope rejection, symmetric random-walk MH, Gaussian Gibbs, bounded slice sampling, ACF/ESS, analytic Gaussian mean-field solution | Distribution PDFs/quantiles, precision solve | Posterior parameters, target moments, autocorrelation, covariance |
| 09 Supervised learning | Standardizer, ridge model assembly, logistic regression, kNN, Gaussian NB, CART-style tree, stump boosting; Adaline update in notebook | lstsq primitive; random forest, SVM, perceptron references | Gradients, held-out scores, probability normalization, reference predictions |
| 10 Unsupervised learning | PCA model assembly, k-means++, Lloyd iteration, scalar Gaussian-mixture EM | SVD primitive; DBSCAN, Isolation Forest, supervised LDA comparison | Reconstruction/subspaces, monotonic objectives, label-invariant agreement |
| 11 Kernels/probabilistic models | RBF, kernel ridge, exact GP posterior, expected improvement, finite-grid BO loop | Cholesky/triangular solves; SciPy hyperparameter optimization; sklearn GP reference | Same-model posterior/covariance agreement, PSD, EI limits |
| 12 Time series/signals | Spectrum normalization, trailing average, AR model/forecast, Joseph-form Kalman update | FFT and least-squares primitives | Known amplitudes, AR coefficients, scalar filter solution |
| 13 Decisions | Epsilon-greedy, UCB, Thompson sampling, value/policy iteration, tabular Q-learning | Linear policy-evaluation solve | Analytic values, Bellman residuals, regret identity, learned policy |
| 14 Neural computation | Scalar reverse-mode graph, vectorized binary MLP/backpropagation | NumPy matrix operations and sigmoid primitive | Finite differences for all MLP parameters, shared-node autodiff, nonlinear fit |

## Integrated cases

| Notebook | Connected methods | Concrete output |
|---|---|---|
| 15 Tracking | Linear algebra + probability + Kalman estimation | Estimated trajectory, covariance, RMSE, mismatch experiment |
| 16 Parameter estimation | RK4 + optimization + likelihood | Fitted decay rate, objective profile, residuals |
| 17 Resource allocation | LP relaxation + integer dynamic programming | Feasible decisions, integrality gap, capacity frontier |
| 18 Classifier investigation | Preprocessing + prediction + bootstrap + CV | Accuracy/probability scores, interaction hypothesis, calibration bins |
| 19 Queue capacity | Event simulation + queue theory + replications | Waiting/capacity tradeoff and replication uncertainty |
| 20 Bandit comparison | Bayesian updating + simulation + decisions | Regret trajectories and distributions across runs |

## Boundaries of version 0.1.0

This is broad introductory coverage with deeper worked methods, not an
exhaustive implementation of every subfield. No general-purpose tensor engine,
deep RL, GPU training, sparse PDE framework, general variational inference,
causal discovery, or production deployment platform is included. The scope is
explicit rather than represented by empty modules or placeholder notebooks.
