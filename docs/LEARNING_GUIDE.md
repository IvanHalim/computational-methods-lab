# Learning guide

Open the [offline book](../book/index.html). Each notebook starts in a fresh namespace and generates its own data. To reconstruct a method, pause before a code cell, write down the next intermediate quantity, and compare it with the printed value. A difference at a pivot row, a local derivative or a rejected proposal tells you more than a mismatch at the end of an experiment.

| Path | Prerequisites | Chapters and destination |
|---|---|---|
| Numerical computing | Vector norms, matrix products, derivatives | 01 → 02 → 03 → 05 → 16. Trace a pivot, lose orthogonality, measure order, then determine how much a coarse integrator shifts a fitted rate |
| Uncertainty | Expectation, variance, elementary probability densities | 04 → 07 → 08 → 11. Move from independent sampling error to correlated chains, then condition a joint Gaussian at an unobserved point |
| Statistical learning | Array indexing, gradients and train/test splits | 01 → 04 → 09 → 10 → 14 → 18. Construct gradients, measure sensitivity to initialization, then separate representation selection from held-out evaluation |
| Sequential decisions | Conditional probabilities and sums over states | 05 → 06 → 07 → 13 → 17 → 19 → 20. Compare feasible improvements, exact optima, uncertain costs and cumulative regret |
| Dynamics and signals | Matrix algebra, basic ODEs and Gaussian noise | 02 → 03 → 12 → 15 → 16. Infer a changing hidden state in one case and unknown physical parameters in another |

For a first encounter with Python arrays, inspect the shapes and multiplication in chapters 00 and 02. Chapter 03 uses Taylor expansion. Chapter 05 uses the chain rule and quadratic forms. Chapter 08 assumes conditional probability, and chapter 11 uses covariance matrices and linear solves. The inverse problem draws on all four ideas. Chapter 14 builds the scalar chain rule before using matrix differentials.

## Four connections to work through

- In chapters 02 and 05, minimizing a positive-definite quadratic gives precisely the equations solved by CG. Trace two conjugate directions, then compare the one-step gradient in curvature-scaled coordinates.
- In chapters 02, 08 and 11, a factorization changes coordinate systems. Trace what diagonal scaling does to CG, what whitening does to a Gaussian random walk, and how a triangular solve removes shared variation from a GP posterior.
- In chapters 03 and 16, an accurate optimization of a discretized model can yield a systematically shifted physical rate. Match the discrete and continuous decay factors by hand before inspecting the fitted values.
- In chapters 04, 07, 18 and 19, identify the independent unit before calculating a standard error. It can be a held-out observation, an antithetic pair, a completely retrained model on a new dataset, or a whole queue replication.

Worked exercises include a checked solution in the lesson. The final exercises invite independent extensions. For a new experiment, keep the small analytic anchor, change one condition and record the budget and diagnostic you used. The [implementation table](COVERAGE.md) identifies which updates to look for in the source.
