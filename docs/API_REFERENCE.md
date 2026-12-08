# API reference

## Public imports

```python
from varclus_ace import MixedDataEncoder, VarClusACE, gpu_info, native_available, native_version
```

Current package version:

```python
import varclus_ace
print(varclus_ace.__version__)  # 0.4.0a4
```

# `VarClusACE`

```python
VarClusACE(
    *,
    encoding="auto",
    max_bins="auto",
    smoothing="auto",
    cv=5,
    optimization="auto",
    max_second_eigenvalue="auto",
    max_clusters=None,
    representatives_per_cluster="auto",
    supervised_weight="auto",
    quality="auto",
    backend="auto",
    component="principal",
    matrix="correlation",
    proportion=None,
    screening="auto",
    output="encoded",
    categorical_features=None,
    numerical_features=None,
    integer_as_categorical="auto",
    add_missing_indicators="auto",
    max_categories=256,
    min_category_count=2,
    rare_category_fraction=0.005,
    tuning_sample_size=50_000,
    clustering_sample_size="auto",
    positive_label=None,
    woe_clip=8.0,
    n_jobs=None,
    random_state=42,
)
```

`VarClusACE` is a `TransformerMixin` and `BaseEstimator`. Constructor arguments are stored without mutation so the estimator remains cloneable by scikit-learn.

## `VarClusACE` parameters

| Parameter | Type | Default | Meaning |
|---|---|---:|---|
| `encoding` | string | `"auto"` | Preprocessor mode. Binary supports `woe`/`target`; multiclass supports `multiclass_woe`; regression supports `target`/`target_mean`; target-free supports `unsupervised`. |
| `max_bins` | integer or `"auto"` | `"auto"` | Maximum/candidate numerical quantile bins. Explicit values must be at least two. |
| `smoothing` | positive float or `"auto"` | `"auto"` | Regularization strength. Automatic mode selects by out-of-fold loss. |
| `cv` | integer | `5` | Internal cross-fitting folds before reduction for class/sample constraints. Must be at least two. |
| `optimization` | string | `"auto"` | Candidate-search budget: `auto`, `fast`, `balanced`, or `thorough`. |
| `max_second_eigenvalue` | non-negative float or `"auto"` | `"auto"` | Second-eigenvalue split threshold. `auto` resolves to 1.0 for principal correlation. Covariance `auto` uses the average variance. Centroid mode leaves this criterion off. |
| `max_clusters` | positive integer or `None` | `None` | Optional upper bound on final cluster count. |
| `representatives_per_cluster` | positive integer or `"auto"` | `"auto"` | Explicit fixed count, or adaptive one/two policy. |
| `supervised_weight` | float in `[0,1]` or `"auto"` | `"auto"` | Weight on predictive score in final representative ranking. |
| `quality` | string | `"auto"` | Clustering refinement: auto resolves to fast for large fits; explicit `fast`, `balanced`, and `exact` are available. |
| `backend` | string | `"auto"` | Correlation engine: `auto`, `python`, `rust`, or `gpu`. GPU preference falls back to CPU if unavailable or if execution fails. Covariance ignores native kernels and uses Python. |
| `component` | string | `"principal"` | `principal` uses the leading eigenvector. `centroid` uses the normalized vector of ones and cannot be combined with a numeric `max_second_eigenvalue`. |
| `matrix` | string | `"correlation"` | `correlation` standardizes. `covariance` centers only and divides the Gram product by $n$. |
| `proportion` | positive float or `None` | `None` | Explained-variance floor. `None` leaves it off, except the centroid default. A value above 1 is a percentage. |
| `screening` | string | `"auto"` | `auto` applies conservative prefiltering; `none` keeps all features active. |
| `output` | string | `"encoded"` | `encoded` returns selected numerical encodings; `original` returns selected raw columns. |
| `categorical_features` | list of names/indices or `None` | `None` | Explicit categorical overrides. |
| `numerical_features` | list of names/indices or `None` | `None` | Explicit numerical overrides. |
| `integer_as_categorical` | boolean or `"auto"` | `"auto"` | Treatment of integer dtypes. |
| `add_missing_indicators` | boolean or `"auto"` | `"auto"` | Target-free numeric missing-indicator policy. |
| `max_categories` | integer | `256` | Maximum categorical bins including potential rare bucket. Must be at least two. |
| `min_category_count` | integer | `2` | Absolute minimum count before rare pooling. |
| `rare_category_fraction` | float in `[0,1)` | `0.005` | Relative minimum count before rare pooling. |
| `tuning_sample_size` | integer | `50000` | Maximum finite sample used to estimate numerical quantile edges. |
| `clustering_sample_size` | integer, `"auto"`, or `None` | `"auto"` | Rows used for structural correlation. Auto bounds large O(n p^2) workloads; `None` forces all rows. |
| `positive_label` | any hashable label or `None` | `None` | Explicit event class for binary targets. |
| `woe_clip` | positive float | `8.0` | Symmetric cap on WOE values. |
| `n_jobs` | integer or `None` | `None` | Adaptive per-feature parallelism; large fits use all workers. Use `1` to force a single worker or `-1` to force all workers. |
| `random_state` | integer or `None` | `42` | Seed for folds and quantile subsampling. |

## `VarClusACE` methods

### `fit(X, y=None)`

Fits preprocessing, screening, clustering, and representative selection. Returns `self`.

Even though no transformed matrix is returned, the method uses cross-fitted training encodings internally.

### `fit_transform(X, y=None, **fit_params)`

Fits the complete selector and returns selected training data. In supervised mode the returned training encodings are out-of-fold.

Additional `fit_params` are currently ignored.

### `transform(X)`

Applies fitted mappings and returns selected columns. Requires the same number of columns and, for DataFrames, all fitted column names. DataFrame columns are reordered to the fitted order for encoded output.

### `get_support(indices=False)`

Returns a boolean mask over original features. With `indices=True`, returns selected original-feature integer indices.

### `get_feature_names_out(input_features=None)`

Returns selected encoded names when `output="encoded"`, or selected original names when `output="original"`. The `input_features` argument is currently ignored.

### `cluster_summary()`

Returns a copy of the cluster-level diagnostics DataFrame.

### `score_observations(X)`

Returns one column per cluster for each row. Correlation components are applied to columns standardized with the training mean and population scale. Covariance components are applied to centered columns. Coefficients are the leading eigenvector, or equal centroid weights $1/\sqrt{m}$.

This does not replace `transform`, which still returns the selected columns.

### `feature_diagnostics()`

Returns a copy of the complete original-feature diagnostic DataFrame, including screened features.

## `VarClusACE` learned attributes

### Input and preprocessing

| Attribute | Meaning |
|---|---|
| `n_features_in_` | Number of original input variables. |
| `feature_names_in_` | Original fitted feature names. |
| `preprocessor_` | Fitted `MixedDataEncoder`. |
| `input_profile_` | Original-feature profile DataFrame. |

### Screening

| Attribute | Meaning |
|---|---|
| `feature_status_` | Per-original-feature status: `active`, `all_missing`, `constant`, `identifier_like`, or `fallback`. |
| `active_feature_indices_` | Original indices included in clustering. |
| `active_features_` | Names included in clustering. |
| `dropped_feature_indices_` | Original indices excluded before clustering. |
| `dropped_features_` | Names excluded before clustering. |
| `screening_summary_` | Counts by screening status. |

### Clustering and selection

| Attribute | Meaning |
|---|---|
| `quality_` | Resolved clustering quality. |
| `cluster_model_` | `ClusterModel` containing clusters, the correlation or covariance, feature table, cluster table, scoring coefficients, and backend telemetry. |
| `backend_` | Actual correlation backend used: `python`, `rust`, or `gpu`. |
| `device_` | GPU device/backend description when GPU execution was used, otherwise `None`. |
| `backend_reason_` | Planner/fallback explanation when applicable. |
| `native_available_` | Whether the compiled extension was available. |
| `gpu_used_` | Whether this fit actually executed the GPU correlation backend. Use `gpu_info()` for explicit device discovery. |
| `signal_strength_` | Normalized strength derived from the upper quartile of positive OOF gains. |
| `supervised_weight_` | Resolved predictive weight. |
| `representatives_per_cluster_` | Dictionary from cluster ID to selected count. |
| `selected_feature_indices_` | Selected original indices. |
| `selected_features_` | Selected original names. |
| `support_mask_` | Boolean mask over original features. |
| `selected_encoded_indices_` | Selected columns in encoded-column space. |
| `selected_encoded_features_` | Names of selected encoded columns. |
| `selected_feature_names_out_` | Names returned by `get_feature_names_out`. |

### Diagnostics

| Attribute | Meaning |
|---|---|
| `feature_diagnostics_` | Full merged feature diagnostics. |
| `best_params_` | Resolved selector policies and thresholds. |
| `diagnostics_` | Compact run summary. |

# `MixedDataEncoder`

```python
MixedDataEncoder(
    *,
    encoding="auto",
    max_bins="auto",
    max_categories=256,
    min_category_count=2,
    rare_category_fraction=0.005,
    smoothing="auto",
    cv=5,
    optimization="auto",
    tuning_sample_size=50000,
    categorical_features=None,
    numerical_features=None,
    integer_as_categorical="auto",
    add_missing_indicators="auto",
    positive_label=None,
    woe_clip=8.0,
    n_jobs=None,
    random_state=42,
    output_dtype="float32",
)
```

Parameters shared with `VarClusACE` have the same meaning.

## Additional parameter

| Parameter | Type | Default | Meaning |
|---|---|---:|---|
| `output_dtype` | floating NumPy dtype or dtype string | `"float32"` | Dense returned matrix dtype. Integer dtypes are rejected; internal calculations still use `float64`. |

## `MixedDataEncoder` methods

### `fit(X, y=None)`

Fits full-data mappings. It does not expose out-of-fold training output.

### `fit_transform(X, y=None, **fit_params)`

Fits mappings and returns out-of-fold supervised encodings for training rows. Target-free output is the fitted transformation itself.

### `transform(X)`

Applies full-training mappings to new rows.

### `get_feature_names_out(input_features=None)`

Returns all encoded-column names. The argument is currently ignored.

### `feature_diagnostics()`

Returns one row per original feature.

## `MixedDataEncoder` learned attributes

| Attribute | Meaning |
|---|---|
| `n_features_in_` | Original input width. |
| `feature_names_in_` | Fitted original names. |
| `output_dtype_` | Resolved NumPy dtype. |
| `mode_` | Actual encoding mode after fallback. |
| `requested_mode_` | Initially requested/resolved mode before fallback. |
| `fallback_reason_` | Reason for target-free fallback or `None`. |
| `target_type_` | `binary`, `multiclass`, `continuous`, `none`, or unsupported type label. |
| `classes_` | Sorted classes for classification, otherwise `None`. |
| `n_folds_` | Actual number of internal folds. |
| `feature_kinds_` | Mapping from original name to inferred kind. |
| `optimization_` | Resolved search budget. |
| `feature_states_` | Internal fitted state per original feature. |
| `feature_names_out_` | Encoded-column names. |
| `feature_groups_` | Encoded-column-to-original-feature integer mapping. |
| `original_feature_quality_` | OOF predictive gain or target-free quality per original feature. |
| `best_params_` | Mode, fallback, optimization, folds, and per-feature bin/smoothing decisions. |

# Input requirements

## DataFrame

- column names must be unique;
- transform data must contain every fitted column;
- extra or missing columns cause shape/name errors;
- encoded transform reorders columns to fitted order.

## Array

- must be two-dimensional;
- synthetic names `x0`, `x1`, ... are assigned during fit;
- transform width must equal fit width;
- mixed object arrays are accepted but pandas conversion controls inferred dtypes.

## Target

- length must equal `X` rows;
- one-dimensional targets are used directly;
- a two-dimensional `(n, 1)` target is normalized to one dimension;
- continuous multioutput targets are reduced to the first output with a `RuntimeWarning`;
- missing target values are rejected;
- binary, multiclass, or continuous targets are supported for supervised operation.

# Exceptions and warnings

| Condition | Behavior |
|---|---|
| Duplicate DataFrame names | `ValueError`. |
| Non-2D input | `ValueError`. |
| Target length/dimension mismatch | `ValueError`. |
| Missing target value | `ValueError`. |
| Invalid positive label | `ValueError`. |
| Unsafe cross-fitting target | `RuntimeWarning`, then target-free fallback. |
| Unsupported target type | `RuntimeWarning`, then target-free fallback. |
| Invalid parameter domain | `ValueError`. |
| Transform before fit | scikit-learn `NotFittedError`. |
| Transform schema mismatch | `ValueError`. |

# Return types

| Estimator/mode | Return type |
|---|---|
| `MixedDataEncoder` | Dense NumPy array. |
| `VarClusACE(output="encoded")` | Dense NumPy array. |
| `VarClusACE(output="original")` with DataFrame input | DataFrame. |
| `VarClusACE(output="original")` with array input | NumPy array. |


# Native backend utilities

```python
from varclus_ace import gpu_info, native_available, native_version

native_available()
native_version()
gpu_info()
```

`gpu_info()` returns a dictionary with `available`, `name`, `backend`, `device_type`, and `reason`.

## Backend semantics

- `auto`: NumPy BLAS for the Gram product above 3,000 rows or 16 columns. At or below both limits, Rust pair-dots are used when the extension is installed. Above the GPU gate, a usable adapter can still run the GPU kernel. NumPy is used when the extension is missing.
- `python`: force the NumPy reference correlation.
- `rust`: prefer native float64 CPU correlation; if the native kernel fails, fall back once to NumPy.
- `gpu`: prefer the float32 wgpu kernel; if GPU discovery or execution fails, fall back to Rust CPU and then NumPy CPU.


### `timings_`

Per-stage wall-clock timings populated after `fit` or `fit_transform`, including preprocessing, input profiling, group collapse, screening, clustering, selection/diagnostics, output slicing, and total fit time.
