# Experiment guide

Run from the project root after installation. The six cases, study profiles and CLI use the NumPy/SciPy core. The notebooks add plots, worked examples, and external reference estimators.

```bash
cml list
cml run parameter-estimation --seed 42 --output artifacts/decay.json
cml run all --seed 42 --output artifacts/experiments.json
python scripts/reproduce_results.py --seed 42 --output artifacts/experiment_summary.json
python scripts/run_studies.py --profile fast --seed 42 --output artifacts/numerical_studies.json
python scripts/run_studies.py --profile extended --seed 42 --output artifacts/extended_studies.json
```

The first JSON contains trajectories and residuals. The case summary retains the fitted parameter estimates, forward-error sweep, training/held-out scores, simulation means and standard errors. The study JSON contains the controlled comparisons below. Fixed seeds allow a repeat on the same stack. Independent replications supply information about variation within the specified model. Float64 libraries can produce small numerical differences across platforms.

| Study / chapter | Fast profile | Extended profile | Quantity to examine |
|---|---|---|---|
| Conditioning and QR / 01–02 | Four perturbation conditions and four nearly dependent matrices | Same | Input change versus solution change. Compare orthogonality defect to reconstruction error |
| Differences and discretizations / 01, 03 | 16 derivative steps and five meshes per integrator | Same | Absolute error against an exact answer. Count right-hand-side or integrand evaluations |
| Curvature / 02, 05 | Four Hessian scalings, two coordinate systems, 200-update cap. Dense CG on a 24-dimensional SPD system | Same | Include rejected objective calls. Compare actual residuals and physical gradients |
| Monte Carlo / 07 | 32 independent estimates per design at 128, 512 and 2,048 function evaluations | 256 estimates | Empirical RMSE against an exact integral and average pair-based or IID SE |
| Mixing / 08 | Four chains per setting, 300 discarded and 1,800 retained states | 12 chains, 300 discarded and 8,000 retained | Long-axis mean error, acceptance, constant-chain count and median single-chain ESS at up to 200 lags |
| Clustering / 10 | Six datasets per overlap setting, five starts each | 30 datasets, 12 starts | Within-dataset inertia range and matched-label accuracy. Only the training inertia chooses the start |
| Inverse problem / 16 | 24 datasets with 21 training and 10 future observations | 200 datasets | Local parameter SE against between-fit SD, marginal interval hits, paired future MSE differences |
| Classification / 18 | 12 independent datasets, each with 400 training and 200 held-out cases | 80 datasets | Four training folds select a feature representation. Refit before final scoring. Pair test Brier differences within each dataset |

The two flagship notebooks also show individual seed-42 trajectories or probability predictions. In the decay study the hypothetical sensor changes and the competing models share observations within each comparison. The 24 repeated datasets use new noise streams. In the classifier study, training standardization and feature selection are repeated for every fold and dataset. The analytic oracle uses generator knowledge solely for evaluation.

Tracking reports the spread of a paired improvement over 24 sensor sequences in chapter 15. The deterministic allocation case has an exact feasibility check and a dual bound. The queue case runs eight independent paths per service rate with 6,000 arrivals each, discarding the first 1,000. The bandit case retains all 20 final regrets per method at a horizon of 1,000. Independent units and budgets differ across these experiments. [Observed results and limitations](../IMPROVEMENT_REPORT.md)
