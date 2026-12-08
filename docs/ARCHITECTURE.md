# Architecture

## Design objective

The library exposes one scikit-learn transformer that can accept mixed tabular data and return a compact feature set without requiring a separate imputer, categorical encoder, correlation filter, or variable-selection step.

The architecture intentionally separates preprocessing, clustering, and selection so each layer can be validated independently and later moved to native kernels without changing the public API.

## End-to-end flow

```mermaid
flowchart LR
    A[Raw DataFrame or 2-D array] --> B[Schema validation]
    B --> C[Type inference]
    C --> D[Cross-fitted supervised encoding or target-free encoding]
    D --> E[One clustering vector per original feature]
    E --> F[Input profiling and conservative screening]
    F --> G[Correlation matrix]
    G --> H[Divisive variable clustering]
    H --> I[Structural diagnostics]
    D --> J[Out-of-fold predictive quality]
    I --> K[Adaptive structural + predictive score]
    J --> K
    K --> L[One or two representatives per cluster]
    L --> M[Encoded output or selected original columns]
```

## Module map

| Module | Responsibility |
|---|---|
| `preprocessing.py` | Public `MixedDataEncoder` estimator. |
| `_preprocessing_common.py` | Schema conversion, target preparation, fold assignment, type inference, binning, category pooling, transformation, and parameter validation. |
| `_preprocessing_fit.py` | Fit orchestration, per-feature parallelism, target fallback, numeric candidate search, and target-free encodings. |
| `_preprocessing_supervised.py` | Vectorized binary, multiclass, and regression encoders based on fold sufficient statistics. |
| `_preprocessing_types.py` | Internal immutable-by-convention state carried for each original feature. |
| `_backend.py` | Runtime planner and Python/Rust/GPU correlation dispatch. |
| `clustering.py` | Correlation dispatch, eigendecomposition, quartimax split, reassignment, local search, and cluster diagnostics. |
| `rust/src/cpu.rs` | Rayon-parallel float64 CPU correlation. |
| `rust/src/gpu.rs` | wgpu device discovery, buffers, dispatch, and readback. |
| `rust/src/correlation.wgsl` | Portable GPU correlation compute shader. |
| `selector.py` | Public `VarClusACE`, input profiling, screening, adaptive defaults, cluster representative selection, output assembly, and diagnostics. |

## The three internal spaces

Let the raw data contain `p` original features and `n` observations.

### Original-feature space

This is the user schema:

```math
X \in \mathcal{X}^{n \times p}.
```

Columns may be numeric, categorical, boolean, datetime, or mixed with missing values. Screening, clusters, `get_support()`, and `selected_features_` are defined here.

### Encoded-column space

The preprocessor produces a dense numerical matrix:

```math
Z \in \mathbb{R}^{n \times q}.
```

Usually `q=p` for binary classification, regression, and target-free categorical encoding. In multiclass classification with `C` classes, an original feature can produce `C` encoded columns, so `q` can approach `pC`. Target-free numerical features can produce an additional missing-indicator column.

`feature_groups_` maps every encoded column back to its original feature index.

### Clustering-representation space

Variable clustering requires exactly one vector per original feature:

```math
H \in \mathbb{R}^{n \times p}.
```

A one-column encoded block is copied directly. A multi-column block is centered, standardized, and collapsed to the first right-singular direction. This keeps multiclass encodings grouped as one logical variable.

## Fit lifecycle

`VarClusACE.fit` deliberately invokes `MixedDataEncoder.fit_transform`, not `fit(...).transform(...)`. The clustering representation is therefore built from out-of-fold encodings whenever a supervised target is available.

```mermaid
sequenceDiagram
    participant U as User
    participant V as VarClusACE
    participant P as MixedDataEncoder
    participant C as clustering core

    U->>V: fit(X, y)
    V->>P: fit_transform(X, y)
    P-->>V: OOF encoded training matrix
    V->>V: profile + screen + collapse groups
    V->>C: cluster active original features
    C-->>V: clusters + R² diagnostics
    V->>V: select representatives
    V-->>U: fitted selector
```

The fitted full-data mappings are still stored by the preprocessor. A later call to `transform(X_new)` uses those full-training mappings to score new data.

## Transform lifecycle

```mermaid
flowchart LR
    A[New data] --> B[Schema and feature-name validation]
    B --> C[Apply fitted bins and category mappings]
    C --> D[Apply full-training encodings]
    D --> E{output}
    E -->|encoded| F[Selected encoded columns]
    E -->|original| G[Selected raw input columns]
```

No clustering or variable selection is recomputed during `transform`.

## State model

Each original feature has a `_FeatureState` containing:

- original name and inferred kind;
- fitted encoding mode;
- number of bins or retained levels;
- output column names;
- selected smoothing value;
- leakage-resistant quality;
- numeric bin edges or categorical mapping;
- full-training encoding lookup;
- unknown-value fallback;
- robust median and scale when target-free;
- missing-indicator configuration;
- feature-level diagnostics.

`VarClusACE` then adds selector-level state: input profile, feature status, active and dropped indices, cluster model, structural and predictive scores, selected original indices, selected encoded indices, and resolved automatic policies.

## Numerical precision

- Input encoding calculations and clustering are performed in `float64`.
- `MixedDataEncoder` returns `float32` by default through `output_dtype`.
- `VarClusACE` currently does not expose `output_dtype`; it uses the preprocessor default.
- Correlation and eigensolver calculations cast the clustering representation back to `float64`.

## Current execution backend

Version 0.4.0a5 uses a hybrid runtime:

- pandas/scikit-learn/NumPy/Joblib for mixed-data preprocessing and estimator contracts;
- a PyO3 extension for categorical row codes, numeric quantile binning, and correlation;
- Rust pair-dots for tiny correlation matrices and NumPy BLAS above the measured crossover;
- a wgpu/WGSL float32 correlation path for sufficiently large workloads;
- NumPy correlation as the correctness reference and the automatic Gram product once BLAS is faster;
- NumPy eigendecomposition and Python hierarchy/local-search orchestration after correlation.

`backend="auto"` does not probe the GPU for small problems. Above the current workload threshold it probes a high-performance adapter and may dispatch to GPU. `backend="gpu"` is a resilient preference: GPU discovery/execution failures are recorded and fall back to the measured faster CPU Gram path.

The next architectural migration boundary is selected from measured stage timings; fold/bin/class sufficient-statistics and lookup transformation remain primary native-kernel candidates, alongside further clustering hot-path work.
