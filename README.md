# Computational Methods Lab

An executable curriculum for understanding, implementing, testing, and applying
computational methods. Version **0.1.0** covers fourteen subject areas and six
integrated case studies, with a reusable Python package and step-by-step Jupyter
notebooks. All experiments run locally on a CPU, without API keys or runtime
dataset downloads.

**Start here:** [Learning guide](docs/LEARNING_GUIDE.md) ·
[Coverage and depth](docs/COVERAGE.md) · [Validation report](VALIDATION_REPORT.md) ·
[Limitations](docs/LIMITATIONS.md) · [References](docs/REFERENCES.md)

## Install

Use **Python 3.11 or newer**. The delivered validation report states the exact
Python and library versions actually exercised. Create an isolated environment
from this extracted project directory:

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Or in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell activation is restricted, call `.venv\Scripts\python.exe` directly
instead of `python` in the commands below; changing system execution policy is
not necessary.

```bash
python -m pip install -e ".[learn,dev]"
python -m ipykernel install --user --name cml --display-name "Computational Methods Lab"
python -m jupyterlab
```

Open `notebooks/00_start_here.ipynb` and select the **Computational Methods Lab**
kernel. The `learn` extra provides notebooks, plots, and reference estimators;
`dev` provides tests, lint, and build tools. `python -m pip install .` installs
only the NumPy/SciPy core. Internet is needed for initial package installation,
but not for the notebooks or bundled experiments afterward.

For the exact tested dependency set on a compatible platform, install with:

```bash
python -m pip install -c requirements-tested.txt -e ".[learn,dev]"
```

## Curriculum

| Notebook | Subject |
|---|---|
| 01 | Floating-point arithmetic, conditioning, gradient checks |
| 02 | Linear systems, factorizations, eigenvalues, SVD, iterative solves |
| 03 | Differentiation, roots, quadrature, ODEs, heat equation |
| 04 | Estimation, intervals, bootstrap, permutation tests |
| 05 | Gradient, momentum, Newton, BFGS, box constraints |
| 06 | Graph search, knapsack, assignment, exact and heuristic TSP |
| 07 | Monte Carlo, variance reduction, Markov chains, Brownian motion |
| 08 | Conjugacy, rejection sampling, MCMC, variational approximation |
| 09 | Regression, classification, trees, ensembles, SVMs |
| 10 | PCA, k-means, mixture EM, density clustering, anomaly detection |
| 11 | Kernel ridge, Gaussian processes, Bayesian optimization |
| 12 | Fourier analysis, filters, autoregression, Kalman estimation |
| 13 | Bandits, finite MDPs, planning, tabular Q-learning |
| 14 | Scalar autodiff, backpropagation, a binary neural network |
| 15–20 | Tracking, parameter estimation, allocation, classifier evaluation, queues, bandits |

Each chapter includes explanations, equations, runnable examples, plots,
verification, limitations, and exercises. The coverage table distinguishes
custom implementations, NumPy/SciPy primitives, and reference-library examples.
The project is an educational lab, not a replacement for production numerical
libraries or a claim of exhaustive treatment of every subject.

## Run experiments

```bash
cml list
cml run tracking --seed 42 --output artifacts/tracking.json
cml run all --output artifacts/experiments.json
```

The equivalent module command is `python -m cml.cli run tracking`.

## Verify and reproduce

```bash
python -m pytest
python -m ruff check src tests scripts
python scripts/execute_notebooks.py
python scripts/export_book.py
python -m build
```

The default notebook runner uses a new kernel for each notebook, explicitly
running the same Python interpreter as the command. On hosts that block local
sockets, use `python scripts/execute_notebooks.py --engine process`: it executes
each notebook in a clean IPython child process and captures figures and outputs.
The delivered run used this process mode; see the validation report. It writes executed notebooks and a JSON
execution record under `artifacts/`. Export produces a linked, searchable HTML
index and static chapter pages. The ZIP includes pre-executed notebooks and an
HTML book under `book/` for immediate reading without a Jupyter server.

## Repository layout

```text
src/cml/           Reusable methods and six experiment functions
notebooks/         Executed teaching notebooks, independently runnable
tests/             Analytic, reference, invariant, and failure-case tests
scripts/           Notebook execution, HTML export, reproducibility reporting
docs/              Curriculum, API guide, assumptions, data provenance, sources
evidence/          Actual validation logs and experiment metrics from this build
book/              Offline HTML reading edition
```

Notebook walkthroughs expose intermediate steps and verify agreement with the
package. Teaching code is not copied from the Numerical Recipes books or the
older numerical-recipes repository. See [CONTRIBUTING.md](CONTRIBUTING.md) for the
standard for adding a chapter. Code and original text use the MIT license;
bundled reference data and dependencies retain their own licenses and attribution.
