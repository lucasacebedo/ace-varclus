# Frequently asked questions

## Should I use `VarClusACE()` without parameters?

Yes. That is the preferred default path. Explicit parameters are mainly for governance constraints, parity studies, or nested validation.

## Does the library accept categorical variables and missing values directly?

Yes. No separate imputer or one-hot encoder is required for ordinary mixed DataFrames.

## Does it replace every original value with WOE?

Only for a valid binary target under default supervised mode. Multiclass uses one-vs-rest WOE, regression uses target means, and target-free mode uses robust/frequency encodings.

## Is training encoding leakage-free?

It is internally cross-fitted. The entire selector must still remain inside external cross-validation to prevent feature-selection leakage.

## Why can `fit_transform(X, y)` differ from `fit(X, y).transform(X)`?

The former uses fold-excluded training encodings. The latter applies mappings fitted on all rows, which are intended for new data.

## What happens to unseen categories?

They use a fitted rare bucket when one exists; otherwise they use a mode-specific fallback. Newly occurring missing values use the fallback if missing was absent during fit.

## Why not one-hot encode categoricals?

Target/frequency representations avoid width explosion and provide one compact block per original variable. The trade-off is that supervised encodings require strict leakage control.

## Why is Information Value not used directly for selection?

A near-unique random identifier can have high in-sample IV while having zero out-of-fold predictive value. IV remains available for diagnostics.

## Can I force one variable per cluster?

```python
VarClusACE(representatives_per_cluster=1)
```

## Can I disable screening?

```python
VarClusACE(screening="none")
```

This is useful for audit comparisons, but constants and identifiers can worsen clustering and performance.

## How do I return raw selected categories?

```python
VarClusACE(output="original")
```

## Does `get_support()` refer to encoded columns?

No. It always refers to original input variables.

## Why can selected encoded width exceed selected variable count?

Multiclass features create one WOE column per class. Target-free numeric features can also add a missing-indicator column.

## Does the default call use every clustering option?

No. `VarClusACE()` clusters by the leading eigenvector of a correlation matrix and divides that correlation by $n$. Centroid components, covariance, `proportion`, and `score_observations` are optional and stay off in that default. The frozen Python output is described in [Clustering options](CLUSTERING_OPTIONS.md). Replaying that partition with `backend="auto"` used Rust, because each frozen matrix is at or below 3,000 rows and 16 columns, and the partition matched.

## Is there a GPU backend?

Yes. The native extension includes a portable wgpu/WGSL correlation kernel. On supported systems wgpu can use platform backends such as Metal, Direct3D 12, or Vulkan. `backend="auto"` dispatches only above a conservative workload threshold; `backend="gpu"` prefers GPU and falls back safely to CPU if unavailable or if execution fails. There is no separate CUDA-specific implementation.

## Is the current engine written in Rust?

It is hybrid. Estimator orchestration, mixed-data preprocessing, spectral/clustering control flow, and selection are primarily Python/NumPy/SciPy. Correlation has a PyO3/Rust native CPU path with Rayon and an optional wgpu GPU path; NumPy remains the reference/final fallback.

## Is the library already 1,000× faster?

No. A 1,000× improvement is a stretch target for selected workloads and requires reproducible evidence. Repository benchmarks are workload-specific measurements across the available reference/native paths and do not establish a universal acceleration factor.

## What is the main current bottleneck?

For many rows and moderate width, dense encoding and memory bandwidth matter. For wide data, correlation construction and repeated eigensolvers/local search dominate.

## Can I use time-series data safely?

The outer pipeline can use time-aware validation, but internal target-encoding folds are currently shuffled and not time-aware. Treat this as a limitation.

## Can I use grouped customer data?

Internal folds are not group-aware. Group leakage is possible within an outer training fold.

## Are sample weights supported?

Not yet.

## Can I serialize a fitted selector?

Standard Joblib/pickle should work within compatible environments, but alpha versions do not guarantee cross-version serialized compatibility.

## How do I audit automatic decisions?

Use `input_profile_`, `feature_status_`, preprocessor diagnostics, `feature_diagnostics()`, `cluster_summary()`, `best_params_`, and `diagnostics_`.

## What should I validate before production?

Downstream predictive performance, calibration, out-of-time stability, segment stability, selection stability, unseen/rare/missing rates, cluster drift, and operational latency/memory.
