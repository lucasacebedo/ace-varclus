# Validation protocol

## Functional matrices

Test each target mode against:

- numerical only;
- categorical only;
- mixed dtypes;
- no missing, training missing, and production-only missing;
- unseen categories;
- all-missing and constant variables;
- high-cardinality identifiers;
- rare classes;
- pandas DataFrame and NumPy array inputs;
- `output="encoded"` and `output="original"`.

## Leakage tests

1. A unique identifier with random target must not encode its own target during `fit_transform`.
2. External cross-validation must contain the entire selector inside the pipeline.
3. Binning boundaries in the scalable default must depend on X only.
4. Hyperparameter selection uses fold-excluded predictions.
5. Production `transform` uses mappings learned only from training data.

## Numerical parity

The future Rust path must match the Python reference within explicit tolerances for:

- bin codes;
- counts by fold/bin/class;
- WOE and target means;
- information value and out-of-fold loss;
- correlation matrix;
- cluster membership;
- R² diagnostics and representative selection.

## Predictive acceptance

Compare against:

- no preselection;
- median/mode plus one-hot;
- regularized target encoding;
- native categorical model with raw variables;
- target-free mixed-data selection.

Report ROC AUC, log loss, PR AUC, calibration, feature count, temporal stability, and out-of-time performance for binary credit-risk use cases.
