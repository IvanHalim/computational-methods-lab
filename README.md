# Computational Methods Lab

A CPU-based laboratory in numerical computing, statistics, optimization, simulation, inference, learning and decision-making. Version **0.2.0** contains fourteen subject chapters, six integrated investigations, and an orientation notebook. Each chapter pairs a calculation with an independent check or a deliberately difficult input.

**Start reading** by opening `book/index.html` in the extracted project. The executed notebooks, figures, and formula renderer are bundled for offline use. [HTML book](book/index.html) · [Learning paths](docs/LEARNING_GUIDE.md) · [Implementation depth](docs/COVERAGE.md) · [Improvement and validation report](IMPROVEMENT_REPORT.md)

## Install and run

Use Python 3.11 or later. In the project root, create an environment and activate it using your shell.

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1`. You can also run `.venv\Scripts\python.exe` directly. For the package, CLI, and both experiment profiles the following installation is sufficient.

```bash
python -m pip install .
cml list
cml run tracking --seed 42 --output artifacts/tracking.json
```

For the entire course, install the notebook and development extras. Select the **Computational Methods Lab** kernel and open `notebooks/00_start_here.ipynb`.

```bash
python -m pip install -e ".[learn,dev]"
python -m ipykernel install --user --name cml --display-name "Computational Methods Lab"
python -m jupyterlab
```

The core dependencies are NumPy and SciPy. The learning extra adds plotting, sklearn reference estimators and Jupyter. The development extra adds pytest, Ruff and packaging tools. Installations can use PyPI or a populated local wheelhouse. Experiments run without accounts, services or dataset downloads. On a compatible platform the tested learning stack can be selected with `python -m pip install -c requirements-tested.txt -e ".[learn,dev]"`. [Validation environment](VALIDATION_REPORT.md) · [Data provenance](docs/DATA.md)

## Choose an investigation

| Chapters | What to construct or investigate |
|---|---|
| 01–03 · Numerical computing | Trace elimination on an augmented matrix, construct two conjugate directions, repair a nearly dependent basis, measure finite-difference and integration errors per evaluation |
| 04–06 · Statistics, optimization and discrete methods | Interpret coverage, reconstruct an Armijo search, diagnose stationarity at a boundary, and explain why a knapsack update must read the previous row |
| 07–08 · Simulation and inference | Count independent antithetic pairs, derive MH from probability flow, and measure mixing as target geometry and proposal scale change |
| 09–11 · Statistical learning | Compare regularized estimators, cluster overlapping samples from several starts, derive a GP posterior by removing correlation, and implement a finite-grid acquisition loop |
| 12–14 · Signals, decisions and neural computation | Diagnose aliasing, check a Bellman error bound, accumulate gradients along a shared computation graph and verify every matrix parameter |
| 15–17 · Tracking, inverse problems and allocation | Estimate hidden motion, infer a decay law from noisy measurements, and certify a fractional resource bound |
| 18–20 · Prediction, queues and bandits | Select a classifier on training folds, compare queue capacity costs across replications and quantify variability in exploration regret |

The decay and classifier investigations include a small analytic or fixed-model anchor, a held-out evaluation, and independent whole-dataset replications. For reusable methods and the fast and extended experiment budgets, see the [API guide](docs/API_GUIDE.md) and [experiment guide](docs/EXPERIMENTS.md).

## Reproduce and rebuild

```bash
cml run all --seed 42 --output artifacts/experiments.json
python scripts/reproduce_results.py
python scripts/run_studies.py
python scripts/run_studies.py --profile extended --output artifacts/extended_studies.json
python -m pytest
python -m ruff check src tests scripts
python scripts/build_notebooks.py --check
```

After editing the lesson generator, rebuild the reading edition in this order. The first command regenerates notebook inputs and clears their outputs. The runner then starts a fresh Jupyter kernel per notebook using its own Python interpreter.

```bash
python scripts/build_notebooks.py
python scripts/execute_notebooks.py --in-place
python scripts/export_book.py
python scripts/verify_book.py
python -m build
python scripts/package_release.py --output artifacts/Computational_Methods_Lab.zip
```

On a host without kernel sockets, use `python scripts/execute_notebooks.py --engine process --in-place`. For an optional browser check, run `python scripts/verify_browser.py --browser "/path/to/chrome"` with an installed Chromium browser. This opens the book from local files with HTTP and HTTPS resources blocked.

## Repository layout

| Directory | Contents |
|---|---|
| `src/cml/` | Reusable algorithms, case studies and controlled experiments |
| `notebooks/`, `book/` | Executed notebooks and linked HTML reading edition |
| `scripts/` | Lesson sources, execution, export, experiment and release commands |
| `tests/` | Analytic, reference, invariant, convergence and regression checks |
| `docs/`, `evidence/` | Learning resources, assumptions and recorded measurements |

[Contributing](CONTRIBUTING.md) · [Assumptions and limits](docs/LIMITATIONS.md) · [References](docs/REFERENCES.md) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
