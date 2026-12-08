# varclus-ace

`varclus-ace` is a scikit-learn-compatible transformer for automatic preprocessing, variable clustering, and feature preselection on mixed tabular data.

It accepts numerical, categorical, boolean, datetime, missing, and previously unseen values directly.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from varclus_ace import VarClusACE

model = make_pipeline(
    VarClusACE(),
    HistGradientBoostingClassifier(random_state=42),
)
model.fit(X_train, y_train)
```

No manual imputation, one-hot encoding, WOE calculation, feature-type declaration, or clustering configuration is required for an ordinary pandas DataFrame.

## Current version

`0.4.0-alpha.5`

The default clustering runtime uses the measured faster CPU Gram product: Rust pair-dots for tiny matrices (at most 3,000 rows and 16 columns) and NumPy BLAS above that. Sufficiently large workloads can still be dispatched to the GPU kernel. `backend="rust"` forces the native correlation kernel. NumPy remains the correctness reference.

## What the default does

| Problem | Automatic behavior |
|---|---|
| Binary target | Cross-fitted regularized WOE. |
| Multiclass target | Cross-fitted one-vs-rest WOE vector. |
| Regression target | Cross-fitted smoothed target mean. |
| No safe target | Robust numeric scaling and smoothed log-frequency categorical encoding. |
| Missing values | Explicit supervised bin/level or robust target-free treatment. |
| Rare levels | Absolute/relative pooling with an automatic cap. |
| Constants/all-missing | Screened before clustering. |
| Categorical IDs without OOF signal | Screened before clustering. |
| Clustering effort | `fast` for 25k+ rows or >128 active variables; `balanced` for smaller fits. |
| Predictive weight | Adapted to leakage-resistant OOF signal. |
| Representatives | One, or two when a cluster remains materially multidimensional. |
| Native backend | Rust assigns categorical row codes after the pandas ranking, and bins numeric columns, when the extension is installed. Correlation uses Rust only while it beat NumPy BLAS. |
| GPU | Automatic only above a conservative workload threshold; otherwise the faster CPU Gram. |

Backend selection is normally automatic:

```python
selector = VarClusACE()               # backend="auto"
selector.fit(X_train, y_train)

print(selector.backend_)              # "rust", "gpu", or "python"
print(selector.device_)               # GPU device when used
print(selector.backend_reason_)       # planner decision/fallback reason
```

For reproducibility or validation, force a preferred backend with `backend="python"`, `backend="rust"`, or `backend="gpu"`. GPU preference always falls back to CPU if acceleration is unavailable or fails.

For a binary risk target whose event is not the largest sorted label:

```python
selector = VarClusACE(positive_label="bad")
```

## Installation from source

```bash
git clone https://github.com/lucasacebedo/ace-varclus.git
cd ace-varclus
python -m pip install -e .
```

Development:

```bash
python -m pip install -e ".[dev]"
pytest -q
```

Documentation:

```bash
python -m pip install -e ".[docs]"
mkdocs serve
```

## Minimal use

```python
from varclus_ace import VarClusACE

selector = VarClusACE()
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)

print(selector.selected_features_)
print(selector.cluster_summary())
print(selector.feature_diagnostics())
```

Keep the selector inside the model pipeline during external validation. Fitting it before cross-validation leaks preprocessing and selection decisions from validation folds.

## Native categorical downstream models

Use encoded values internally for selection but return selected raw columns:

```python
selector = VarClusACE(output="original")
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)
```

## Diagnostics

```python
selector.input_profile_
selector.feature_status_
selector.active_features_
selector.dropped_features_
selector.selected_features_
selector.selected_encoded_features_
selector.best_params_
selector.diagnostics_
selector.cluster_summary()
selector.feature_diagnostics()
```

## Documentation

- [Documentation index](docs/DOCUMENTATION_INDEX.md)
- [Getting started](docs/GETTING_STARTED.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Implementation status](docs/IMPLEMENTATION_STATUS.md)
- [Mathematical specification](docs/MATHEMATICAL_SPECIFICATION.md)
- [Mixed-data preprocessing](docs/PREPROCESSING.md)
- [Variable clustering](docs/VARIABLE_CLUSTERING.md)
- [Clustering options](docs/CLUSTERING_OPTIONS.md)
- [Automatic defaults](docs/AUTO_DEFAULTS.md)
- [API reference](docs/API_REFERENCE.md)
- [Diagnostics](docs/DIAGNOSTICS.md)
- [scikit-learn integration](docs/SCIKIT_LEARN_INTEGRATION.md)
- [Performance](docs/PERFORMANCE.md)
- [Validation](docs/VALIDATION.md)
- [Dependency baseline](docs/DEPENDENCIES.md)
- [150-variable example](docs/EXAMPLE_150_VARIABLES.md)
- [Roadmap](docs/ROADMAP.md)
- [Research register](docs/research/README.md)
- [Source links](docs/research/SOURCES.md)
- [Resumen en español](docs/README_ES.md)

## Important boundaries

- the default clustering call uses principal-component correlation and `_safe_correlation` divides by n; centroid, covariance, proportion, and observation scoring are optional;
- targets are normally one-dimensional; `(n, 1)` is normalized and continuous multioutput regression currently uses the first target with a warning;
- internal target-encoding folds are not group-aware or time-aware;
- output is dense;
- sample weights and partial fit are not supported;
- numeric identifiers are not automatically screened;
- alpha diagnostic schemas and automatic thresholds can change before 1.0;
- historical benchmark records do not establish universal acceleration claims.

## License

MIT.
