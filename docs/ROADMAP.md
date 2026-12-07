# Roadmap

The roadmap preserves a simple Python API while progressively replacing expensive reference operations with validated native kernels.

## Versioning principles

- alpha releases can change automatic thresholds and diagnostic schema;
- beta freezes the primary estimator API and serialized-state design;
- release candidates focus on parity, packaging, documentation, and reproducibility;
- `1.0` requires stable behavior and evidence-backed performance claims.

## 0.3 alpha — adaptive Python reference

Current line:

- mixed-data preprocessing;
- leakage-resistant encodings;
- conservative screening;
- divisive variable clustering;
- adaptive quality, predictive weight, and representatives;
- comprehensive diagnostics;
- full technical documentation.

Remaining 0.3 work:

- estimator check suite expansion;
- property-based tests;
- grouped/time-aware design specification;
- richer benchmark matrix;
- stable diagnostic column draft;
- example notebooks/scripts derived from docs.

## 0.4 alpha — native preprocessing core

Goals:

- Rust dictionary encoding for categoricals;
- Rust numeric bin assignment;
- Rust fold/bin/class sufficient-statistics aggregation;
- Rust lookup transformation;
- PyO3/maturin wheels for macOS, Windows, and Linux;
- exact reference parity fixtures;
- automatic Python fallback when native extension is unavailable.

Acceptance:

- exact integer-code/count parity;
- encoded float parity within tolerance;
- no feature-selection differences on reference corpus;
- end-to-end improvement on large mixed datasets;
- no regression on small datasets beyond startup overhead thresholds.

## 0.5 alpha — native correlation and top eigenpairs

Goals:

- fused centering/scaling/correlation;
- tiled symmetric correlation construction;
- top-two eigenpair solver instead of full eigendecomposition where beneficial;
- warm starts from parent clusters;
- cached cluster eigenstate;
- explicit backend telemetry.

Acceptance:

- correlation parity;
- eigen-subspace parity;
- exact cluster partition on non-tie fixtures;
- documented tie behavior;
- reduced wall time and peak allocations for wide data.

## 0.6 alpha — incremental local search

Goals:

- bordered/rank-one leading-eigenpair updates for candidate moves;
- batch ambiguity scoring;
- exact verification of accepted moves;
- cached objective values;
- deterministic parallel candidate evaluation.

Acceptance:

- objective never decreases on accepted moves;
- reference partition parity for exact mode;
- bounded approximation error for balanced mode if algorithms diverge;
- substantial speedup on search-dominated synthetic clusters.

## 0.7 beta — accelerator backend

Goals:

- GPU correlation and reduction kernels;
- Metal support for Apple silicon;
- CUDA support for NVIDIA;
- Vulkan/WebGPU evaluation for portable Windows acceleration;
- measured CPU/GPU break-even planner;
- strict `backend="gpu"` failure semantics;
- observable actual backend.

Acceptance:

- no silent fallback under strict mode;
- parity and predictive gates;
- transfer time included in benchmarks;
- stable wheel installation and device discovery;
- small datasets stay on CPU when faster.

## 0.8 beta — scale and data ecosystem

Goals:

- Arrow/Polars zero-copy inputs where possible;
- chunked/streaming sufficient statistics;
- tiled or out-of-core correlation;
- optional sparse outputs;
- memory budget planner;
- transform streaming.

## 0.9 release candidate

Goals:

- stable public constructors and methods;
- deprecation policy;
- serialized-state versioning;
- complete estimator checks;
- independent benchmark reproduction;
- security and supply-chain review;
- API and mathematical specification freeze;
- migration guide from alpha/beta.

## 1.0 stable

Required evidence:

- cross-platform wheels;
- reference/native parity corpus;
- stable diagnostics core;
- validated binary, multiclass, regression, and target-free behavior;
- group/time-aware leakage controls or an explicit stable limitation;
- documented performance envelope;
- no universal performance claim unsupported by raw benchmarks;
- production-grade installation, API, and governance documentation.

## Post-1.0 research tracks

- downstream-model-aware nested subset optimization;
- stability selection and bootstrap cluster consensus;
- supervised cluster split objectives;
- monotonic/optimal binning modes;
- sample weights and cost-sensitive targets;
- fairness-aware representative constraints;
- federated/distributed sufficient statistics;
- online drift updates;
- reinforcement from repeated modeling pipelines while preserving validation isolation.
