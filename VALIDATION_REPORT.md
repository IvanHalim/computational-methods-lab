# Validation record for version 0.2.0

Local validation ran on 5–6 December 2026 in Asia/Jakarta. The baseline was commit `cdd8709`. The full command record, measured results and scope are in [IMPROVEMENT_REPORT.md](IMPROVEMENT_REPORT.md).

| Check | Observed outcome |
|---|---|
| Original checkout | 124 tests passed, 21 notebooks executed and six case summaries reproduced exactly. [Baseline](evidence/baseline.json) |
| Revised source | 140 tests passed with zero failures or skips. Ruff passed. [Test results](evidence/pytest.txt) · [Lint](evidence/lint.txt) |
| Learning installation | Clean editable installation of `.[learn,dev]` on Python 3.12.16, macOS 13.4 arm64. Dependency consistency passed. [Versions](requirements-tested.txt) · [Dependency check](evidence/pip_check.txt) |
| Notebook construction | Source, stable cell IDs and catalog agreed with the generator. All 21 notebooks executed independently through the Jupyter TCP transport. 140 code cells, 224 Markdown cells, 53 figures, zero error outputs. [Execution](evidence/notebook_execution.json) · [Inventory](evidence/inventory.json) |
| Experiments | Six cases and the fast profile reproduced byte-for-byte in independent processes and in the separately installed core wheel. The extended profile also completed. [Reruns](evidence/reproducibility.json) · [Extended results](evidence/extended_studies.json) |
| Core installation | The clean wheel environment contained pip, the project, NumPy and SciPy. All 19 package submodules imported. The CLI, exact-data parameter recovery, linear solve, allocation and tracking checks passed outside the checkout. [Wheel evidence](evidence/wheel_smoke.json) |
| Reading edition | 22 pages, chapter order and navigation, local paths, heading fragments and exact embedded PNG contents passed. Chrome 158 rendered 293 formulas and 53 figures offline. Chapter search and a 390-pixel viewport passed. [Static check](evidence/html_integrity.json) · [Browser check](evidence/browser.json) |

The isolated source build and wheel-from-source build both succeeded. The teaching ZIP contains 120 files and a SHA-256 manifest covering the other 119 entries. The full test suite and offline reading checks passed on extraction. [Build record](evidence/build.txt)

The original baseline used a fresh IPython process for each notebook. The updated edition used the normal nbclient runner with permission for local sockets. Python 3.11 and 3.13, Windows, Linux, alternative BLAS libraries, other browsers and an interactive JupyterLab UI session were outside this local run. The CI configuration defines additional Python versions. No hosted workflow was invoked for this delivery.

The numerical and statistical results are conditional on the documented synthetic designs. Exact summary reproduction is a check on the code path and environment. The independent replications give the evidence about variability. [Experiment assumptions](docs/EXPERIMENTS.md) · [Method limitations](docs/LIMITATIONS.md)
