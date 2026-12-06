# varclus-ace

`varclus-ace` is a mixed-type variable-clustering and feature-preselection transformer for tabular machine-learning pipelines. It accepts numerical, categorical, boolean, datetime, and missing values directly.

The default call is deliberately small:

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

No manual imputation, one-hot encoding, WOE calculation, or feature-type declaration is required for ordinary pandas DataFrames.

For binary risk targets with labels other than `0/1`, set the event explicitly, for example `VarClusACE(positive_label="bad")`.

## What `auto` does

| Problem | Training representation |
|---|---|
| Binary classification | Cross-fitted, regularized WOE |
| Multiclass classification | Cross-fitted one-vs-rest WOE vector |
| Regression | Cross-fitted smoothed target mean |
| No target or target unsuitable for safe cross-fitting | Robust numeric scaling plus log-frequency categorical encoding |

Numerical variables are quantile-binned before supervised encoding. Missing values are explicit bins whenever observed during training. Categorical missing values are explicit levels. Rare levels are grouped, unseen levels receive a neutral/prior encoding, and integer columns with very low cardinality can be detected as categorical automatically.

## Why cross-fitting matters

Calling `fit_transform(X_train, y_train)` creates out-of-fold encodings: each training observation is encoded without using its own target. The fitted full-data mappings are retained only for `transform(X_test)` or production scoring.

Consequently, this is intentional:

```python
encoder.fit_transform(X, y) != encoder.fit(X, y).transform(X)
```

Keep `VarClusACE` inside the model pipeline so every external cross-validation split refits the complete preprocessing and selection procedure.

Predictive ranking also uses fold-excluded performance. Full-sample information value remains available as a diagnostic, but it does not cause a random high-cardinality identifier to be selected.

## Direct preprocessing

```python
from varclus_ace import MixedDataEncoder

encoder = MixedDataEncoder()
X_train_encoded = encoder.fit_transform(X_train, y_train)
X_test_encoded = encoder.transform(X_test)

print(encoder.get_feature_names_out())
print(encoder.feature_diagnostics())
```

If a target has one class, no variation, or too few observations in a class to cross-fit safely, the default encoder warns and continues with target-free preprocessing. The reason is available in `encoder.fallback_reason_`.

## Selection with native categorical models

WOE is useful for generalized linear models, scorecards, and estimators that require numerical matrices. It is not always desirable when the downstream model already has strong native categorical handling.

Use the supervised encoding internally for clustering and return the selected raw columns:

```python
selector = VarClusACE(output="original")
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)
```

The returned DataFrame preserves the original categorical values and missing data for the downstream estimator.

## Large datasets

The expensive part of cross-fitting is not repeated model fitting. The encoder aggregates sufficient statistics once by feature, bin, class, and fold. Out-of-fold WOE is then obtained by subtracting validation-fold counts from the global counts.

```python
selector = VarClusACE(
    optimization="auto",
    n_jobs=-1,
    quality="balanced",
)
```

`optimization="auto"` reduces the hyperparameter budget as dataset size increases. `fast` uses one bin-count heuristic and one smoothing value; `balanced` and `thorough` evaluate progressively wider out-of-fold candidate sets.

## Diagnostics

```python
selector.selected_features_
selector.selected_encoded_features_
selector.best_params_
selector.diagnostics_
selector.cluster_summary()
selector.feature_diagnostics()
```

The preprocessing diagnostics separate leakage-resistant out-of-fold predictive gain from descriptive metrics such as information value. The variable-level diagnostics contain the cluster, own-cluster R², nearest-cluster R², R² ratio, predictive quality, combined selection score, and selected flag.

## Installation from source

```bash
git clone https://github.com/lucasacebedo/ace-varclus.git
cd ace-varclus
python -m pip install -e .
pytest -q
```

## Status

Current version: `0.2.0-alpha.2`.

Implemented:

- mixed numerical/categorical/datetime inputs;
- explicit missing and unknown handling;
- binary WOE, multiclass WOE, regression target means, and target-free fallback;
- leakage-resistant `fit_transform` and leakage-resistant predictive ranking;
- safe fallback for degenerate or ultra-rare targets;
- automatic bin-count and smoothing budgets;
- parallel per-feature preprocessing;
- mixed-data variable clustering at original-feature level;
- encoded or original-column output;
- scikit-learn pipelines and cloning;
- tests for binary, multiclass, regression, missing, unseen levels, high cardinality, degenerate targets, and pipeline execution.

The preprocessing layer is currently the validated Python reference implementation. The Rust kernel work will port the sufficient-statistics aggregation and bin assignment first because those are the dominant preprocessing kernels and are directly parallelizable.

## Technical documents

- [Mixed-data design](docs/MIXED_DATA.md)
- [Performance plan](docs/PERFORMANCE.md)
- [Validation protocol](docs/VALIDATION.md)
- [Research register](docs/research/README.md)
- [Changelog](CHANGELOG.md)

## License

MIT.
