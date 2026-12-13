# Data provenance

## Generated data

Most notebooks generate their own data from explicit probability distributions,
analytic functions, finite transition matrices, or small resource tables.
Each notebook initializes a local generator. The study runner defaults to seed 42 and uses independently spawned streams across replications. The fixed examples specify their seeds in the lesson. These synthetic examples are designed to expose mechanisms and
provide known answers. They are not measurements of real people or organizations.

The six package experiments are entirely synthetic and require only NumPy/SciPy.
They perform no network access and do not collect user data.

The decay flagship generates known exponential signals at 31 scheduled times and independent Gaussian sensor noise. Both sensor variants share the same noise within a replication. The classifier flagship generates four normal covariates and Bernoulli labels with log-odds three times the product of the first two covariates. Each new dataset has its own fitting, selection and evaluation split. Clustering component labels are retained exclusively for scoring.

## Iris data

Notebooks 09 and 10 use `sklearn.datasets.load_iris()`, a dataset bundled in the
installed scikit-learn distribution. No separate download occurs during execution.
It contains 150 iris flower measurements, four numeric features, and three species.
The binary example in chapter 09 selects versicolor/virginica and maps labels to 0/1.

Sources:

- [scikit-learn load_iris documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)
- [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris)
- Fisher, R. A. (1936), *The use of multiple measurements in taxonomic problems*.

The data is obtained through scikit-learn rather than copied into this repository;
its upstream provenance and licensing remain applicable. This small historical
benchmark is a teaching example, not evidence of performance on contemporary
deployment populations. The remaining sklearn examples use synthetic generators.

## Exported outputs

Executed notebook figures and the evidence JSON are derived from these local
experiments. Re-running on another numerical stack can produce small differences.
Inspect the tested dependency constraints and validation report before comparing
decimals. Runtime timings describe the validation host, not a performance promise.
