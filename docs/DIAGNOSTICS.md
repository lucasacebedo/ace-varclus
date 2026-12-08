# Diagnostics

The library exposes diagnostics at preprocessing, original-feature, cluster, and run-summary levels. All tables are copies, so user modifications do not mutate fitted estimator state.

## Quick inspection

```python
selector.fit(X_train, y_train)

print(selector.diagnostics_)
print(selector.best_params_)
print(selector.cluster_summary())
print(selector.feature_diagnostics())
```

## `selector.diagnostics_`

| Key | Meaning |
|---|---|
| `n_input_features` | Original input width. |
| `n_active_features` | Original features sent to clustering, including a possible fallback. |
| `n_screened_features` | Original features excluded before clustering. |
| `screening_summary` | Counts by status. |
| `n_encoded_features` | Total preprocessor output width before selection. |
| `n_clusters` | Final cluster count. |
| `n_selected_original_features` | Selected original-variable count. |
| `n_selected_encoded_features` | Returned encoded width. Can exceed original selected count in multiclass or target-free missing-indicator cases. |
| `target_type` | Target classification. |
| `encoding_mode` | Actual encoding mode after fallback. |
| `quality` | Resolved clustering quality. |
| `output` | `encoded` or `original`. |

## `selector.best_params_`

This dictionary records resolved selector policies, not downstream model hyperparameters.

| Key | Meaning |
|---|---|
| `encoding` | Actual preprocessor mode. |
| `optimization` | Resolved preprocessing search budget. |
| `quality` | Resolved clustering refinement. |
| `screening` | Requested selector screening policy. |
| `max_second_eigenvalue` | Resolved second-eigenvalue threshold, or `None` when that criterion is off. `auto` on the default path is 1.0. |
| `component` | `principal` or `centroid`. |
| `matrix` | `correlation` or `covariance`. |
| `proportion` | Resolved explained-variance floor, or `None` when that criterion is off. |
| `representatives_per_cluster` | Dictionary of selected count by cluster. |
| `supervised_weight` | Final structural/predictive blend weight. |
| `signal_strength` | Normalized OOF signal strength. |

Per-feature bin counts and smoothing values are stored in:

```python
selector.preprocessor_.best_params_["features"]
```

## Input profile

`selector.input_profile_` has one row per original feature.

| Column | Meaning |
|---|---|
| `feature_index` | Original zero-based position. |
| `feature` | Original name. |
| `input_kind` | Inferred `numerical`, `categorical`, or `datetime`. |
| `input_dtype` | pandas dtype string observed at fit. |
| `n_unique` | Unique observed non-missing values. |
| `unique_ratio` | `n_unique / max(n_observed, 1)`. |
| `missing_rate` | Missing/non-finite fraction. |
| `constant` | Whether observed unique count is at most one. |
| `all_missing` | Whether no observed value exists. |

## Feature status

`selector.feature_status_` is aligned with `feature_names_in_`.

| Status | Meaning |
|---|---|
| `active` | Eligible and used for clustering. |
| `all_missing` | No observed fit value. |
| `constant` | No usable variation in input or clustering representation. |
| `identifier_like` | Supervised categorical near-identifier with negligible OOF gain. |
| `fallback` | Retained solely to prevent an empty output. |

`active_features_` includes `active` and `fallback`. `dropped_features_` contains all other statuses.

## Preprocessor feature diagnostics

```python
selector.preprocessor_.feature_diagnostics()
```

One row is returned per original feature.

### Common columns

| Column | Meaning |
|---|---|
| `feature` | Original name. |
| `kind` | Inferred kind. |
| `mode` | `woe`, `target`, `multiclass_woe`, `target_mean`, `robust`, or `frequency`. |
| `n_bins` | Actual number of numerical bins or categorical levels after pooling. |
| `smoothing` | Selected regularization value. |
| `quality` | OOF predictive gain or target-free quality. |
| `n_outputs` | Number of encoded columns generated. |

### Supervised columns

| Column | Meaning |
|---|---|
| `oof_loss` | Target-specific loss used for tuning. Binary/multiclass: cross entropy. Regression: relative MSE. |
| `oof_baseline_loss` | Prior-only baseline loss. Regression stores raw baseline MSE. |
| `oof_predictive_gain` | Non-negative relative improvement. |
| `missing_bin` | Whether missing had an explicit fit-time bin/level. |
| `information_value` | Full-data binary IV, descriptive only. |
| `mutual_information` | Full-data multiclass bin/class MI, descriptive only. |
| `raw_loss` | Raw regression MSE when available. |

### Target-free columns

Numeric robust rows include `missing_rate`. Categorical frequency rows include `missing_bin`.

## `feature_diagnostics()` merged table

The selector merges structural, predictive, input-profile, screening, and encoding information.

### Structural columns

| Column | Meaning |
|---|---|
| `cluster` | Final cluster ID; `-1` for screened variables. |
| `rs_own` | Squared correlation with own cluster component. |
| `rs_nearest` | Maximum squared correlation with competing cluster components. |
| `rs_ratio` | `(1-rs_own)/(1-rs_nearest)`. |
| `component_loading` | Leading eigenvector coordinate scaled by square root of first eigenvalue. |
| `structural_score` | `1/(1+rs_ratio)`. |

Screened rows have `NaN` structural R² values and zero structural score.

### Predictive columns

| Column | Meaning |
|---|---|
| `predictive_quality` | Original-feature OOF gain from preprocessing. |
| `predictive_rank` | Average percentile rank, with zero-quality values forced to zero. |
| `predictive_score` | Rank multiplied by global signal strength. |
| `selection_score` | Weighted structural/predictive score. |

### Eligibility columns

| Column | Meaning |
|---|---|
| `status` | Screening status. |
| `eligible` | Whether the variable participated in clustering. |
| `selected` | Whether the original variable was retained. |

### Merged profile/encoding columns

The table also includes input kind, dtype, unique count, unique ratio, missing rate, constant/all-missing flags, encoding mode, bin count, smoothing, output count, and available loss/IV/MI diagnostics.

Because input and encoding diagnostics can share names, pandas suffixes may appear for colliding columns in future versions. Treat column names as alpha-level until `1.0`.

## Cluster summary

```python
selector.cluster_summary()
```

| Column | Meaning |
|---|---|
| `cluster` | Cluster ID. |
| `n_features` | Active original variables in the cluster. |
| `eigenvalue_1` | Leading eigenvalue of the cluster correlation submatrix. |
| `eigenvalue_2` | Second eigenvalue, or zero for a singleton. |
| `variance_proportion` | `eigenvalue_1 / n_features`. |
| `n_selected` | Representatives retained from the cluster. |

## Support and names

```python
selector.get_support()            # boolean mask in original-feature space
selector.get_support(indices=True) # original indices
selector.selected_features_        # original names
selector.selected_encoded_features_ # encoded names
selector.get_feature_names_out()   # depends on output mode
```

## Recommended audit export

```python
from pathlib import Path
import json

out = Path("varclus_ace_audit")
out.mkdir(exist_ok=True)

selector.input_profile_.to_csv(out / "input_profile.csv", index=False)
selector.preprocessor_.feature_diagnostics().to_csv(
    out / "encoding_diagnostics.csv", index=False
)
selector.feature_diagnostics().to_csv(
    out / "feature_diagnostics.csv", index=False
)
selector.cluster_summary().to_csv(out / "cluster_summary.csv", index=False)
(out / "diagnostics.json").write_text(
    json.dumps(selector.diagnostics_, indent=2, default=str)
)
(out / "resolved_params.json").write_text(
    json.dumps(selector.best_params_, indent=2, default=str)
)
```

For regulated model development, store these outputs together with package version, source commit, dataset fingerprint, fold seed, and downstream validation results.


## Stage timings

After `fit` or `fit_transform`, `selector.timings_` reports wall-clock seconds for preprocessing, input profiling, group collapse, screening, clustering, selection/diagnostics, output slicing, and total fit. The same dictionary is copied into `selector.diagnostics_["timings_seconds"]`.

Use these timings when optimizing a real workload; they identify the actual dominant stage instead of inferring bottlenecks from dataset dimensions alone.
