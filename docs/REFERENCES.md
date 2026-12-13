# References and further reading

The implementations and teaching text were written for this project. These
resources describe the underlying methods and the reference APIs used in the
notebooks. They are not runtime dependencies or required accounts.

## Numerical computation

- [NumPy linear algebra](https://numpy.org/doc/stable/reference/routines.linalg.html): solve, least squares, SVD, eigenvalues.
- [SciPy integration](https://docs.scipy.org/doc/scipy/reference/integrate.html): quadrature and adaptive ODE solvers beyond the fixed-step examples here.
- [SciPy optimization](https://docs.scipy.org/doc/scipy/reference/optimize.html): minimization, assignment, and linear programming.
- [SciPy linprog](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html): minimization convention, constraints, and bounds used in the allocation case.
- Trefethen and Bau, *Numerical Linear Algebra*: conditioning, factorizations, and iterative methods.
- Boyd and Vandenberghe, [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/): descent, duality, constraints.

## Inference and learning

- [SciPy statistics](https://docs.scipy.org/doc/scipy/reference/stats.html): distributions and reference quantiles.
- Neal, [*Slice Sampling*](https://arxiv.org/abs/physics/0009028): slice construction and interval shrinkage. The implementation here uses bounded full-support brackets.
- Rasmussen and Williams, [*Gaussian Processes for Machine Learning*](https://gaussianprocess.org/gpml/): GP prediction and marginal likelihood.
- [scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html): reference estimators, evaluation, preprocessing, and decomposition.
- [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html): data leakage and fitting transformations only on training data.
- [scikit-learn GaussianProcessRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html): fixed-kernel posterior comparison.

## Simulation and decisions

- Sutton and Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html): bandits, Bellman equations, and tabular learning.
- [SciPy signal processing](https://docs.scipy.org/doc/scipy/reference/signal.html): filtering and spectral tools beyond the elementary examples.
- Standard M/M/1 steady-state identities: utilization rho=lambda/mu, W=1/(mu-lambda), Wq=lambda/[mu(mu-lambda)] under the assumptions stated in chapter 19.

## Reproducible notebooks and the reading edition

- [nbclient execution documentation](https://nbclient.readthedocs.io/en/latest/client.html): fresh-kernel notebook runner.
- [IPython capture utilities](https://ipython.readthedocs.io/en/stable/api/generated/IPython.utils.capture.html): socket-free process runner output capture.
- [nbconvert](https://nbconvert.readthedocs.io/en/latest/): static HTML conversion.
- [MathJax](https://www.mathjax.org/): local formula rendering. MathJax 3.2.2 files are redistributed under their included Apache-2.0 license in `book/assets/mathjax/LICENSE`.

## Read alongside the construction labs

- For the energy geometry in chapter 02, work through the two-dimensional derivation and then compare preconditioned conjugate gradients with chapters 8 and 12 of Shewchuk's notes. [An Introduction to the Conjugate Gradient Method Without the Agonizing Pain](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)
- Chapters 01 and 03 use Taylor expansions and successive refinements to estimate truncation error. [Driscoll and Braun, Fundamentals of Numerical Computation, finite differences](https://fncbook.com/finitediffs/)
- Hastings (1970), *Monte Carlo sampling methods using Markov chains and their applications*, Biometrika 57, 97–109, develops the proposal correction behind the flow calculation in chapter 08. [Original article](https://doi.org/10.1093/biomet/57.1.97)
- The weight-space and function-space views of Gaussian regression meet in the conditioning equations used in chapter 11. [Rasmussen and Williams, GPML chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf)
- Chapter 16 supplies its residuals and Jacobian to a bounded nonlinear least-squares routine. The SciPy reference describes the trust-region method, termination and returned Jacobian. [SciPy least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)
