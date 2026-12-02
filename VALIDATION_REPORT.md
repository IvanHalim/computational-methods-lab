# Validation report — Computational Methods Lab 0.1.0

Validation date: **2026-12-02**. This report records checks performed on the
finished delivery, not a claim of an independent external audit.

## Observed results

| Check | Actual result |
|---|---|
| Automated tests | **124 passed**, zero failures/errors/skips |
| Ruff lint | Passed for src, tests, and scripts |
| Notebook computation | **21/21 passed**, 107 executed code cells, zero error outputs |
| Teaching content | 191 Markdown cells and 44 captured plots |
| Case reproducibility | All six seed-42 summaries identical on a separate rerun |
| Dependency consistency | pip check passed |
| Packaging | Source distribution and wheel built successfully |
| Minimal wheel installation | Installed in a second clean virtual environment; 16 modules imported; tracking and allocation checks passed outside the source directory |
| HTML reading edition | 22 pages generated, local links/assets checked; representative notebook figures visually inspected |

## Execution environment and limits

- Python **3.12.16**, Linux, CPU only, a newly created virtual environment.
- Dependencies were installed from the project's declared extras; the tested
  resolved versions are pinned in `requirements-tested.txt`.
- The host forbids socket creation. Attempts to start normal Jupyter TCP and
  Unix-domain-socket kernels failed before executing notebook code.
- The successful complete run used `--engine process`: **one fresh Python
  process with IPython per notebook**, top-to-bottom real cell execution,
  captured stdout/rich displays, inline plots, and all notebook assertions.
  No previous notebook variables or execution state were reused.
- This verifies notebook computation and ordering, but **does not validate
  Jupyter's messaging transport or interactive JupyterLab browser behavior**.
  A normal nbclient runner and CI workflow are included; that workflow has not
  been run on GitHub, and no repository was pushed or PR created.
- A browser rendering test could not run because no browser binary was installed
  and its download was blocked. HTML export, local-resource/link checks, and
  representative plot inspection succeeded. Full browser rendering remains unverified.
- Python 3.11/3.13, Windows, and macOS are declared/intended compatible targets,
  not platforms tested during this delivery. Use the exact constraints on a
  compatible platform or resolve dependencies normally for another Python version.

## Tested package versions

| Package | Version |
|---|---|
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| pandas | 3.1.2 |
| pytest | 9.2.0 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| ipython | 9.19.1 |
| nbconvert | 7.17.2 |

## Reproducible case results (seed 42)

| Case | Result |
|---|---|
| Tracking | Raw RMSE 1.548835; filtered RMSE 0.606759 |
| Decay parameter | True rate 0.700000; fitted 0.693568 |
| Allocation | Integer value 12.000000; LP bound 12.333333; selected zero-based items 1 and 3 |
| Nonlinear classifier | Logistic accuracy 0.540; kNN 0.675; Gaussian NB 0.435 |
| M/M/1 waiting | Simulated means 3.9511, 1.6336, 0.7544, 0.3412 at service rates 1.0, 1.2, 1.5, 2.0; theory 4.0000, 1.6667, 0.7619, 0.3333 |
| Bandits | Mean final pseudo-regret: epsilon-greedy 36.5100; UCB 46.5875; Thompson 12.7500, over 20 runs of 1,000 steps |

These are illustrative generated-data outcomes, not universal method rankings.
The classifier's modest scores are intentional: its generator has a nonlinear
interaction and irreducible label noise. Chapter 18 investigates that structure
using training-only cross-validation and a separate held-out test set.

## Full notebook execution record

| Notebook | Code cells | Seconds | Result |
|---|---:|---:|---|
| 00_start_here.ipynb | 4 | 2.774 | Passed |
| 01_numerical_foundations.ipynb | 5 | 2.190 | Passed |
| 02_linear_algebra.ipynb | 5 | 1.952 | Passed |
| 03_calculus_and_dynamics.ipynb | 5 | 2.163 | Passed |
| 04_statistics.ipynb | 5 | 2.505 | Passed |
| 05_optimization.ipynb | 5 | 2.130 | Passed |
| 06_discrete_methods.ipynb | 5 | 2.086 | Passed |
| 07_stochastic_simulation.ipynb | 5 | 2.078 | Passed |
| 08_bayesian_inference.ipynb | 6 | 2.745 | Passed |
| 09_supervised_learning.ipynb | 6 | 3.256 | Passed |
| 10_unsupervised_learning.ipynb | 6 | 3.376 | Passed |
| 11_kernels_and_gaussian_processes.ipynb | 5 | 2.953 | Passed |
| 12_time_series_and_signals.ipynb | 5 | 1.786 | Passed |
| 13_decision_making.ipynb | 5 | 2.380 | Passed |
| 14_neural_computation.ipynb | 5 | 3.148 | Passed |
| 15_case_tracking.ipynb | 5 | 2.399 | Passed |
| 16_case_parameter_estimation.ipynb | 5 | 3.010 | Passed |
| 17_case_resource_allocation.ipynb | 5 | 2.657 | Passed |
| 18_case_classifier_evaluation.ipynb | 5 | 3.301 | Passed |
| 19_case_queue_capacity.ipynb | 5 | 2.807 | Passed |
| 20_case_bandit_decisions.ipynb | 5 | 2.990 | Passed |

Timings describe this host and are not benchmark guarantees. The complete
machine-readable run is in `evidence/notebook_execution.json`.

## What the checks establish

- Linear solve residuals, factorization identities, and reference agreement.
- Quadrature/ODE convergence behavior and heat-equation stability handling.
- Analytic and finite-difference gradient checks, including every MLP parameter.
- Correct untrained-model errors, deterministic random seeding, input validation.
- Target sampling moments and covariances, stationary distributions, queue theory.
- PCA subspace agreement, monotone clustering/boosting objectives, GP posterior
  agreement with the same fixed scikit-learn model, and covariance PSD tolerance.
- Bellman solutions and residuals, regret identities, and tabular-policy recovery.
- Notebook schemas, code syntax, clean execution order, and absence of error outputs.

The initial test pass identified untrained-prediction AttributeErrors in three
classifiers; prediction now validates fitted state first. The nonlinear MLP
example required a longer training budget to meet its unchanged accuracy target.
Notebook execution caught two incorrectly escaped display strings, which were
fixed; notebook syntax checks were added. All final tests and notebook checks pass.

## Reproduce

```bash
python -m pip install -c requirements-tested.txt -e ".[learn,dev]"
python -m pytest
python -m ruff check src tests scripts
python scripts/execute_notebooks.py --engine process
python scripts/reproduce_results.py
python scripts/verify_book.py
python -m build
```

Use the default nbclient engine on a system with working local kernel sockets:
`python scripts/execute_notebooks.py`. For the reading edition, run execution
with `--in-place` and then `python scripts/export_book.py`.

Evidence files include pytest text/XML, lint, dependency checks, notebook run
records, experiment results, independent reproduction agreement, build output,
and a clean wheel installation smoke test. `SHA256SUMS.txt` covers delivered
files (except itself). Domain and algorithm limitations are listed in
`docs/LIMITATIONS.md` and within each chapter.
