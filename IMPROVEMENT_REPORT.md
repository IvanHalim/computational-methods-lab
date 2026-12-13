# Computational Methods Lab improvement report

The lab now follows two questions across disciplines. Can we identify a physical decay law from noisy measurements, and can a classifier recover a known interaction on fresh observations? Both investigations start with small correctness anchors, distinguish numerical and statistical error, and repeat the entire estimation procedure. All fourteen subject areas and six original cases remain. [Reading edition](book/index.html) · [Coverage by method](docs/COVERAGE.md)

## Baseline established from the checkout

I exported commit `cdd8709` to a separate directory and ran its original code, tests, case summaries and notebooks. The checkout had one untracked Finder metadata file. The release excludes it.

| Baseline check | Observed on this host |
|---|---|
| Existing tests | 124 passed in 61.71 s, including gradient, reference, convergence and invariant checks |
| Clean notebook execution | 21/21 in isolated IPython processes, 107 code cells, zero error outputs |
| Original teaching material | 191 Markdown cells and 44 embedded figures in the delivered notebooks |
| Six seed-42 summaries | Every parsed value matched the committed experiment summary exactly. The full CLI run and standalone tracking command also completed |
| Original book verifier | 22 expected pages, zero reported missing local paths or remote assets. Its checks skipped URL fragments and JavaScript rendering |

The original QR example used two well-separated columns, and the pivot example printed only the first pivot index. MH gave the correct acceptance ratio but offered no way to see the bias from dropping repeated states. The neural chapter checked every parameter without showing the intermediate matrix derivatives. The decay case assumed a known initial state and scored the observations used for fitting. Chapter 18 changed from the package's 600-row dataset to an 800-row dataset for its structural comparison and printed both final test scores without a training-only selection rule. The original tests and analytic examples provided anchors worth keeping. [Baseline measurements](evidence/baseline.json)

## Implementation and rationale

- **Linear algebra and optimization.** Chapter 02 traces each operation on the augmented system, builds two CG iterates from the energy minimization equations and checks them against the package. Controlled experiments compare residual and solution error, reconstruction and orthogonality, and CG work under variable scaling. Optional second-pass modified Gram–Schmidt accumulates the correction into the triangular factor. Jacobi preconditioning uses the diagonal in the residual inner products. Chapter 05 reconstructs every trial in the first Armijo decision, derives projected stationarity and counts rejected function evaluations. [Linear algebra](book/02_linear_algebra.html) · [Optimization](book/05_optimization.html)
- **Simulation and inference.** Pair means and their SE are constructed from individual draws. Equal-cost experiments include an integrand for which antithetic pairing is detrimental. A two-state probability-flow calculation shows exactly how a jump-only record changes the distribution. Eight continuous MH transitions are reconstructed and checked against the package. Multiple chains probe proposal scale, target correlation and whitening. The GP chapter derives conditioning from an independent Gaussian residual, then reconstructs latent and noisy covariances using a two-observation Cholesky solve. [Simulation](book/07_stochastic_simulation.html) · [Bayes](book/08_bayesian_inference.html) · [Gaussian processes](book/11_kernels_and_gaussian_processes.html)
- **Autodiff and learning.** A shared graph records each edge's contribution, including two operands that point to the same node. A two-observation network derives and checks all four parameter blocks against both a separately coded forward loss and the package. Chapters 09–10 include a one-stump residual update and replicated clustering experiments that select by inertia and score recovered memberships separately. [Neural computation](book/14_neural_computation.html) · [Clustering](book/10_unsupervised_learning.html)
- **Two flagship cases.** The decay case retains its original one-rate RK4 profile and adds a joint amplitude/rate fit, three equally sized observation designs, a solver refinement experiment, local covariance, a sensor-offset stress test and ten held-out future measurements. A separate scalar profile independently checks the joint optimum. The classifier case retains its three fixed baselines and now uses the same 400/200 partition for selection and evaluation. Scaling is fitted within each training fold. An external pipeline checks the custom logit with matched regularization. Both cases repeat on new datasets. [Decay investigation](book/16_case_parameter_estimation.html) · [Classifier investigation](book/18_case_classifier_evaluation.html)
- **The rest of the progression.** Worked examples cover finite-difference step choice, quadrature and ODE error per evaluation, binomial uncertainty in coverage experiments, the direction of a knapsack update, aliasing, a Bellman residual bound, paired tracking error, an LP upper-bound certificate, independent queue-cost differences and bandit mean-regret uncertainty. The experiment profile uses the same package functions as the lessons. [Learning guide](docs/LEARNING_GUIDE.md) · [Study designs and budgets](docs/EXPERIMENTS.md)

### Defects and inconsistencies corrected

| Observed problem | Correction and check |
|---|---|
| The optimizer returned `converged=True` at $x=10^{20}$ for $f(x)=x$. Subtracting one from the coordinate rounded back to the same float | Compute the projected mapping as the gradient clipped between signed distances to the bounds. The regression covers unconstrained and interior box points. Both now correctly report a stalled line search |
| CG accepted a nonsymmetric matrix when all entries were small enough for the default absolute symmetry tolerance | Check the symmetry defect relative to the matrix infinity norm before Cholesky. The same asymmetric example is rejected at three scales |
| The old binary logit calculation returned zero loss and zero derivative for a correct label at logit 40 | Evaluate each class's softplus and sigmoid tail directly. Logistic regression and the MLP share the calculation. Tests compare with the small analytic terms with zero absolute tolerance. The MLP also rejects a column of labels that NumPy could silently broadcast into a square array |
| The “naive” summation used the Python built-in, whose behavior depends on the interpreter | Perform the left-to-right additions explicitly and retain `math.fsum` as the independent reference |
| Exported Unicode headings used percent-encoded DOM IDs. The initial enhanced checker found 32 heading links whose decoded targets were missing | Normalize heading IDs during export. The static checker follows fragments, verifies navigation in catalog order and compares every embedded PNG with the executed notebook. Chrome checks the live DOM, MathJax output, images, index search and a narrow viewport |
| The release script scanned arbitrary untracked files. The learning extra required pandas without using it | Build the ZIP from project input directories, selected evidence and the local TeX/SVG assets. Reject symbolic links in release paths. The new learning installation and notebooks ran without pandas |

## Experimental findings

| Experiment | Measurement and interpretation |
|---|---|
| Conditioning and QR | At row separation $10^{-9}$, a relative input perturbation of roughly $10^{-10}$ changed the solution by 0.40 while the measured residual against the supplied right-hand side rounded to zero. At column separation $10^{-8}$, the one-pass QR orthogonality defect was $9.13\times10^{-9}$ and the two-pass defect was $2.27\times10^{-16}$. Both reconstructed the input closely |
| Differentiation and integration | The smallest observed central-difference error for exp at one was $5.86\times10^{-11}$ at $h=10^{-5}$ on the tested grid. At $h=10^{-16}$ the two sampled values rounded together. Refining 32 to 64 steps gave error ratios of 4.00 for trapezoid, 16.00 for Simpson, 2.01 for Euler and 16.21 for RK4 on the smooth benchmarks |
| Scaling | Jacobi scaling reduced the model condition number from about 23,480 to 8.69 and dense CG required 24 updates versus 51. Armijo on a quadratic of curvature ratio 1,000 used 1,998 objective calls and reached its 200-update budget. Exact diagonal rescaling solved it in one update. At ratio 1,024, backtracking aligned with the binary-friendly curvature and the original coordinates needed just two updates |
| Monte Carlo | At 2,048 evaluations and 256 replications, exp-integral RMSE fell from 0.01112 to 0.00187 with antithetic pairs. For the symmetric squared integrand it rose from 0.00166 to 0.00236. The covariance within a pair explains the reversal |
| MCMC | At correlation 0.95 and 1,800 retained draws, isotropic proposal scale 1 gave median long-axis ESS 50 across four chains. The known-covariance whitening experiment gave 209. With 12 chains of 8,000 draws the corresponding medians were 177 and 784. The estimates truncate at 200 lags. The Gaussian geometry is known here |
| Clustering | Across 30 datasets per setting and 12 starts per dataset, mean matched-label accuracy of the lowest-inertia fit was 1.000 at component SD 0.4 and 0.674 at SD 1.4. The optimizer can improve its objective while the generating labels remain ambiguous |
| Decay | The clean seed-42 joint fit gave $A=1.38884$ and $k=0.64748$ for generating values 1.4 and 0.65. On these same observations Euler with $h=0.2$ shifted the fitted rate by −0.04017 relative to exact integration. RK4 shifted it by +0.00000169. With a sensor offset, fitting the offset reduced future RMSE from 0.11858 to 0.03121. Over 200 new datasets, each marginal nominal 95% parameter interval covered 189 times. The paired future MSE reduction was 0.00923 with Monte Carlo SE 0.00022 |
| Classification | In 80 independently regenerated datasets the mean held-out Brier scores were 0.25064 for training prevalence, 0.25251 for raw logistic regression, 0.15849 for the training-selected representation and 0.15440 for the oracle. The mean paired raw-minus-selected difference was 0.09402 with Monte Carlo SE 0.00138 |

The original six seed-42 summary fields still match the baseline measurements, including the known-start rate 0.693568 and integer optimum 12. The complete fast and extended profiles retain all specified seeds and conditions. Agreement on these simulations supports conclusions about their particular designs. Dense matrices, smooth known models, stationary signals and IID measurement noise each impose limits on transfer. [Case evidence](evidence/experiment_summary.json) · [Fast studies](evidence/numerical_studies.json) · [Extended studies](evidence/extended_studies.json) · [Assumptions](docs/LIMITATIONS.md)

## Execution record

Validation took place on 5–6 December 2026 in Asia/Jakarta, on macOS 13.4 arm64 with CPython 3.12.16. Paths in the following commands denote the actual validation locations. Run the equivalent portable commands from the README after activating your own environment.

```bash
ROOT="$PWD"
PY=/Users/ivan/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12
BASE=/private/tmp/cml-baseline-cdd8709
LEARN=/private/tmp/cml-learn-020/bin/python
CORE=/private/tmp/cml-core-020/bin/python
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
export MPLCONFIGDIR=/private/tmp/cml-mpl IPYTHONDIR=/private/tmp/cml-ipython
export JUPYTER_RUNTIME_DIR=/private/tmp/cml-jupyter
```

**Original checkout.** The test environment used the original declared extras. The local export and explicit import path insulated the baseline from subsequent edits.

```bash
"$PY" -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -e ".[learn,dev]"
mkdir -p "$BASE"
git archive HEAD | tar -x -C "$BASE"
cd "$BASE"
export PYTHONPATH="$BASE/src"
"$ROOT/.venv/bin/python" -m pytest -q
"$ROOT/.venv/bin/python" -m cml.cli list
"$ROOT/.venv/bin/python" -m cml.cli run tracking --seed 42 --output /private/tmp/cml-baseline-tracking.json
"$ROOT/.venv/bin/python" -m cml.cli run all --output /private/tmp/cml-baseline-all.json
"$ROOT/.venv/bin/python" scripts/reproduce_results.py --output /private/tmp/cml-baseline-summary.json
"$ROOT/.venv/bin/python" scripts/execute_notebooks.py --engine process
"$ROOT/.venv/bin/python" scripts/verify_book.py
unset PYTHONPATH
cd "$ROOT"
```

**Revised learning environment.** A second clean environment installed the revised extras from the package metadata. The resolved distribution versions are in `requirements-tested.txt`. The test run, linter and dependency checks passed. All 21 notebooks executed top-to-bottom in fresh local TCP kernels. The final run had 140 code cells, 224 Markdown cells, 53 figures and zero error outputs. Chapter sources and the catalog matched the generator byte-for-byte at the cell-source level. [Tests](evidence/pytest.txt) · [Notebook run](evidence/notebook_execution.json) · [Inventory](evidence/inventory.json)

```bash
"$PY" -m venv /private/tmp/cml-learn-020
"$LEARN" -m pip install --disable-pip-version-check -e ".[learn,dev]"
"$LEARN" scripts/build_notebooks.py
"$LEARN" scripts/execute_notebooks.py --in-place
"$LEARN" scripts/build_notebooks.py --check
"$LEARN" -m pytest -q --junitxml=evidence/pytest.xml | tee evidence/pytest.txt
"$LEARN" -m ruff check src tests scripts | tee evidence/lint.txt
"$LEARN" -m pip --disable-pip-version-check --no-cache-dir check | tee evidence/pip_check.txt
"$LEARN" scripts/export_book.py
"$LEARN" scripts/verify_book.py
"$LEARN" scripts/verify_browser.py --browser "$CHROME" --output evidence/browser.json
```

The static check passed on all 22 HTML pages. Chrome 158 rendered 293 formulas, loaded all 53 notebook figures and resolved heading links with HTTP and HTTPS resources blocked. The index filtered to the decay chapter and that chapter fit a 390-pixel viewport. I visually inspected the orthogonality, equal-budget Monte Carlo and sensor-offset plots, corrected crowded tick labels and the prediction-band legend, then regenerated the edition. [Static integrity](evidence/html_integrity.json) · [Browser measurements](evidence/browser.json)

**Experiments.** Both profiles completed. Separate processes produced byte-identical copies of the seed-42 case summary and fast study JSON on this stack. The extended profile was measured once. [Rerun record](evidence/reproducibility.json)

```bash
"$LEARN" -m cml.cli list
"$LEARN" -m cml.cli run all --output artifacts/experiments.json
"$LEARN" scripts/reproduce_results.py
"$LEARN" scripts/run_studies.py --output artifacts/numerical_studies.json
"$LEARN" scripts/run_studies.py --profile extended --output artifacts/extended_studies.json
"$LEARN" scripts/reproduce_results.py --output artifacts/repeat_cases.json
"$LEARN" scripts/run_studies.py --output artifacts/repeat_studies.json
cmp artifacts/experiment_summary.json artifacts/repeat_cases.json
cmp artifacts/numerical_studies.json artifacts/repeat_studies.json
```

**Packaging and isolated core installation.** I built a wheel in an isolated build environment using local cached wheels for setuptools and wheel. I installed it into a third, fresh environment and tested from outside the repository with isolated Python imports. The installed distributions were pip, NumPy, SciPy and the lab. The five Python examples in the API guide also executed independently against this wheel. [Wheel installation](evidence/wheel_install.txt) · [Import and numeric checks](evidence/wheel_smoke.json)

```bash
export PIP_NO_INDEX=1
export PIP_FIND_LINKS="/private/tmp/llmt-core-wheels /private/tmp/llmt-learn-wheels"
"$LEARN" -m build --wheel --outdir artifacts/dist
"$PY" -m venv /private/tmp/cml-core-020
"$CORE" -m pip --disable-pip-version-check --no-cache-dir install --no-index \
  --find-links /private/tmp/llmt-core-wheels artifacts/dist/computational_methods_lab-0.2.0-py3-none-any.whl
cd /private/tmp
"$CORE" -I "$ROOT/scripts/verify_wheel.py" --output "$ROOT/evidence/wheel_smoke.json"
"$CORE" -m pip --disable-pip-version-check --no-cache-dir check
/private/tmp/cml-core-020/bin/cml list
/private/tmp/cml-core-020/bin/cml run all --output /private/tmp/cml-core-all.json
"$CORE" -I "$ROOT/scripts/reproduce_results.py" --output /private/tmp/cml-core-cases.json
"$CORE" -I "$ROOT/scripts/run_studies.py" --output /private/tmp/cml-core-studies.json
cd "$ROOT"
cmp /private/tmp/cml-core-all.json artifacts/experiments.json
cmp /private/tmp/cml-core-cases.json evidence/experiment_summary.json
cmp /private/tmp/cml-core-studies.json evidence/numerical_studies.json
"$LEARN" -m pip --disable-pip-version-check --no-cache-dir install -c requirements-tested.txt -e ".[learn,dev]"
```

**Distribution and extracted project.** The isolated default build produced a source distribution and built its wheel from that source distribution. I reinstalled that wheel and repeated the core smoke test. The source distribution contains 127 files, including five book assets and licenses. The first source-build inspection found unused MathJax files retained from the previous setuptools manifest. Pruning the asset directory before adding the five release files corrected the build. The complete development checkout still has its original vendored dependencies. [Build record](evidence/build.txt)

Each HTML chapter now embeds the SHA-256 of its executed notebook text, with line endings normalized. The verifier diagnosed stale exports before regeneration. This also catches a Markdown or code change that leaves the figures identical.

The ZIP contains 120 unique files including its manifest. Its 119 file digests passed, and an independent file-name and content check found no excluded environment, cache, nested archive, private-key block or recognized credential-token pattern. The extracted project passed the full 140-test suite, generator-source comparison and static HTML checks. Its headless offline browser measurements matched the development checkout. A fresh process-engine run of the extracted decay notebook passed as well.

```bash
"$LEARN" -m build --outdir artifacts/dist
"$CORE" -m pip --disable-pip-version-check --no-cache-dir install --no-index --no-deps --force-reinstall \
  artifacts/dist/computational_methods_lab-0.2.0-py3-none-any.whl
(cd /private/tmp && "$CORE" -I "$ROOT/scripts/verify_wheel.py" --output /private/tmp/cml-wheel-from-sdist.json)
cmp /private/tmp/cml-wheel-from-sdist.json evidence/wheel_smoke.json
"$LEARN" scripts/package_release.py --output artifacts/Computational_Methods_Lab.zip
unzip -tq artifacts/Computational_Methods_Lab.zip
unzip -q artifacts/Computational_Methods_Lab.zip -d /private/tmp/cml-release-final-020
cd /private/tmp/cml-release-final-020/computational-methods-lab
LC_ALL=C shasum -a 256 -c SHA256SUMS.txt
export PYTHONPATH="$PWD/src"
"$LEARN" -m pytest -q
"$LEARN" scripts/build_notebooks.py --check
"$LEARN" scripts/verify_book.py
"$LEARN" scripts/execute_notebooks.py --engine process --pattern '16_*.ipynb'
"$LEARN" scripts/verify_browser.py --browser "$CHROME" --output /private/tmp/cml-final-browser.json
cmp /private/tmp/cml-final-browser.json evidence/browser.json
unset PYTHONPATH
cd "$ROOT"
"$LEARN" scripts/package_release.py --output /private/tmp/cml-repacked-020.zip
cmp artifacts/Computational_Methods_Lab.zip /private/tmp/cml-repacked-020.zip
```

**Environment and failed checks during development.** The sandbox initially blocked PyPI DNS and local kernel sockets. The installation used approved PyPI access and the final nbclient runs used approved local sockets. The book uses local assets. A new test initially expected Euler's state error below 0.002 on unequal observation intervals and measured 0.002158. The exact discrete product of the step factors supplies the correct implementation oracle for this grid. The final test checks that discrete answer to an absolute tolerance of $2\times10^{-14}$, alongside independent continuous-time and refinement checks. The original suite's assertions were retained. Only macOS arm64, Python 3.12 and the recorded library versions were executed locally. Interactive JupyterLab controls, hosted CI and other platforms remain unverified.

## Remaining high-value work

1. Extend the decay investigation to correlated measurement noise and an estimated noise scale. Compare likelihood profiles or simulation-based intervals with the local covariance approximation under late-only designs.
2. Extend CG to sparse linear operators and count preconditioner construction, memory and application costs separately. Dense Cholesky validation currently dominates initialization at larger sizes.
3. Stress the sampler on a separated multimodal target and compare multiple-chain diagnostics with known mode masses. The current Gaussian whitening experiment supplies unusually favorable geometric information.
4. Study classifier representation selection when the interaction is unknown or drifts between training and test populations. The present oracle and prespecified feature are specific to the generator.
