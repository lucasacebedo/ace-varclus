# Implementation status

Version documented: **0.3.0a1**.

This page is the authoritative boundary between current behavior and future intent.

## Implemented and exercised by tests

- scikit-learn-compatible `MixedDataEncoder` and `VarClusACE` estimators;
- pandas DataFrame and two-dimensional array inputs;
- numeric, categorical, boolean, and datetime inference;
- user overrides for categorical and numerical columns;
- explicit missing handling;
- rare-level pooling and maximum-category control;
- binary cross-fitted regularized WOE;
- binary cross-fitted smoothed target-rate encoding;
- multiclass one-vs-rest cross-fitted WOE;
- regression cross-fitted smoothed target means;
- target-free robust numeric scaling and log-frequency categorical encoding;
- automatic fallback when the target cannot be cross-fitted safely;
- out-of-fold predictive gain used for selection quality;
- full-sample IV and mutual information retained only as diagnostics;
- conservative screening of all-missing, constant, and categorical identifier-like features;
- non-empty fallback when all variables are screened;
- divisive correlation-based variable clustering;
- automatic `fast` versus `balanced` clustering effort;
- adaptive structural/predictive weighting;
- adaptive one-or-two representatives per cluster;
- encoded and original-column output modes;
- support masks, feature names, cluster summaries, and detailed diagnostics;
- cross-platform CI on Windows, macOS, and Linux for Python 3.10 and 3.13.

## Implemented but alpha-level

The following contracts exist but may evolve before `1.0`:

- exact thresholds used by `"auto"` policies;
- names and columns of diagnostic DataFrames;
- the automatic identifier-like rule;
- the formula mapping out-of-fold gain to predictive weight;
- the adaptive second-representative policy;
- direct multiclass one-vs-rest WOE expansion;
- internal serialization of `_FeatureState` objects;
- performance behavior under nested parallelism.

## Not currently implemented

- Rust native core;
- Metal, CUDA, Vulkan, WebGPU, or any GPU execution;
- a `backend` parameter;
- out-of-core or streaming fit;
- sparse encoded output;
- `partial_fit` or online updates;
- monotonic optimal binning;
- mixed-integer-programming bin optimization;
- sample weights;
- grouped or time-series cross-fitting;
- survival targets;
- multilabel targets;
- true multioutput regression;
- distributed execution;
- model-specific wrapper that jointly optimizes downstream estimator performance;
- automatic persistence format with backward-compatibility guarantees;
- universal 10× or 1,000× performance claims.

## Important implementation boundaries

### `y` must be one-dimensional

The current validation rejects two-dimensional targets before target-type dispatch. Multioutput regression is therefore unsupported in practice, even though an unreachable internal branch contains an alpha warning.

### `encoding="target"` for multiclass

The current target dispatcher accepts `"target"` for multiclass, but the supervised encoder still uses one-vs-rest WOE. Treat this value as an alias in the current alpha, not as a multiclass posterior-mean encoder.

### Numeric identifiers are not automatically screened

The identifier-like rule currently applies only to inferred categorical variables. Numeric account numbers or identifiers should be explicitly removed or overridden until a robust numeric-ID detector is added.

### Dense materialization

The encoded matrix is materialized densely. Very large `n × q` problems can therefore be memory-bound even when sufficient-statistics aggregation itself is efficient.

### Historical benchmarks are reference-engine measurements

The benchmark JSON files in the repository measure the Python/NumPy path on a specific machine and synthetic data. They are not Rust/GPU results and are not contractual service-level claims.

## Roadmap intent

The public API is designed so factorization, bin assignment, sufficient-statistics aggregation, correlation construction, and eigensolver operations can later move to Rust and accelerator kernels without changing normal Python usage. See [Roadmap](ROADMAP.md).
