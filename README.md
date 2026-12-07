# varclus-ace

`varclus-ace` is a mixed-type variable-clustering and automatic feature-preselection transformer for tabular machine-learning pipelines. It accepts numerical, categorical, boolean, datetime, missing, and previously unseen values directly.

The default API remains deliberately small:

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

No manual imputation, one-hot encoding, WOE calculation, feature-type declaration, or clustering configuration is required for ordinary pandas DataFrames.

For binary risk targets whose event is not the largest sorted label, declare it explicitly:

```python
selector = VarClusACE(positive_label="bad")
```

## Default behavior

`VarClusACE()` now resolves the complete preprocessing and selection policy from the training data.

| Decision | Automatic default |
|---|---|
| Binary target | Cross-fitted, regularized WOE |
| Multiclass target | Cross-fitted one-vs-rest WOE vector |
| Regression target | Cross-fitted smoothed target mean |
| No usable target | Robust numeric scaling and categorical log frequency |
| Missing values | Explicit supervised bin/level or robust target-free treatment |
| Constant/all-missing variables | Screened before clustering |
| High-cardinality categorical identifiers without OOF signal | Screened before clustering |
| Clustering effort | `balanced` up to 256 active variables, then `fast` |
| Predictive weight | Adapted to the reliability of out-of-fold signal |
| Representatives per cluster | One by default; two when the cluster remains materially two-dimensional |

If every input variable is degenerate, the selector keeps one fallback column so that the pipeline still executes instead of returning an empty design matrix.

The full policy is documented in [Automatic defaults](docs/AUTO_DEFAULTS.md).

## Leakage resistance

`fit_transform(X_train, y_train)` produces out-of-fold encodings: each training observation is encoded without using its own target. The mappings fitted on all training rows are retained only for `transform(X_test)` and production scoring.

Consequently, this is intentional:

```python
encoder.fit_transform(X, y) != encoder.fit(X, y).transform(X)
```

Keep `VarClusACE` inside the model pipeline so every external cross-validation split refits preprocessing, screening, clustering, and selection using only its training fold.

Predictive ranking uses fold-excluded gain relative to a fold-excluded prior-only baseline. Information value and mutual information remain available as descriptive diagnostics, but they do not drive selection by themselves.

## Direct preprocessing

```python
from varclus_ace import MixedDataEncoder

encoder = MixedDataEncoder()
X_train_encoded = encoder.fit_transform(X_train, y_train)
X_test_encoded = encoder.transform(X_test)

print(encoder.get_feature_names_out())
print(encoder.feature_diagnostics())
```

A target with one class, no variation, or too few observations for safe cross-fitting triggers a warning and an automatic target-free fallback. The reason is available in `encoder.fallback_reason_`.

## Native categorical downstream models

For estimators with strong native categorical handling, use supervised encoding only for redundancy analysis and return selected raw columns:

```python
selector = VarClusACE(output="original")

X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)
```

The returned DataFrame preserves original categories and missing values.

## Large datasets

The encoder aggregates sufficient statistics once by feature, fold, bin, and class. It does not construct a one-hot matrix and does not refit the encoder separately for every fold.

The default is already adaptive:

```python
selector = VarClusACE(n_jobs=-1)
```

`optimization="auto"` reduces binning and smoothing search as `n × p` grows. `quality="auto"` reduces clustering refinement for wide datasets. Default screening also removes unusable columns before the correlation and eigensolver stages.

Explicit controls remain available:

```python
selector = VarClusACE(
    optimization="fast",
    quality="fast",
    screening="none",
)
```

`screening="none"` restores the unfiltered clustering path for audit or parity studies.

## Diagnostics

```python
selector.selected_features_
selector.selected_encoded_features_
selector.active_features_
selector.dropped_features_
selector.feature_status_
selector.best_params_
selector.diagnostics_
selector.cluster_summary()
selector.feature_diagnostics()
```

Feature status values are:

- `active`: used in clustering;
- `constant`: no usable variation after preprocessing;
- `all_missing`: no observed value;
- `identifier_like`: high-cardinality categorical variable without out-of-fold predictive gain;
- `fallback`: retained only because every candidate was otherwise screened.

The cluster summary reports how many representatives were retained from each cluster. Feature diagnostics combine input profile, encoding diagnostics, structural R² measures, predictive quality, final score, and selection status.

## Installation from source

```bash
git clone https://github.com/lucasacebedo/ace-varclus.git
cd ace-varclus
python -m pip install -e .
pytest -q
```

## Status

Current version: `0.3.0-alpha.1`.

Implemented:

- automatic mixed numerical/categorical/datetime preprocessing;
- binary WOE, multiclass WOE, regression target means, and target-free fallback;
- explicit missing, rare, unknown, and degenerate-target handling;
- leakage-resistant encodings and predictive ranking;
- conservative default feature screening;
- adaptive clustering effort and supervised weighting;
- adaptive one-or-two representatives per cluster;
- encoded or original-column output;
- scikit-learn pipeline, cloning, feature-name, and support-mask contracts;
- cross-platform CI on Windows, macOS, and Linux.

The current preprocessing layer remains the validated Python reference. Native Rust kernels will target category factorization, bin assignment, sufficient-statistics aggregation, matrix materialization, and correlation construction in that order.

## Technical documents

- [Automatic defaults](docs/AUTO_DEFAULTS.md)
- [Mixed-data design](docs/MIXED_DATA.md)
- [Performance plan](docs/PERFORMANCE.md)
- [Validation protocol](docs/VALIDATION.md)
- [Research register](docs/research/README.md)
- [Changelog](CHANGELOG.md)

## License

MIT.
