# Roadmap

The roadmap preserves a minimal Python API while moving bottlenecks into validated native kernels.

## 0.4 alpha — Rust + first GPU backend

Current line:

- PyO3/maturin native extension;
- Rust 2024;
- Rayon-parallel float64 CPU correlation;
- symmetric upper-triangle CPU optimization;
- wgpu/WGSL GPU correlation;
- automatic Rust/GPU planner;
- resilient GPU preference with automatic CPU fallback;
- NumPy reference/fallback;
- backend/device/fallback telemetry;
- cross-platform source builds and wheel workflow.

0.4 acceptance:

- Rust correlation parity with NumPy;
- clustering parity on deterministic fixtures;
- install/test matrix on Windows, macOS, and Linux;
- GPU code compilation on supported targets;
- hardware GPU validation before publishing speed claims;
- small workloads remain on CPU by default.

## 0.5 alpha — native top eigenpairs

Goals:

- compute only the first two eigenpairs where the algorithm only needs two;
- Rust symmetric eigensolver path;
- block power/Lanczos/LOBPCG evaluation;
- warm starts from parent clusters;
- cached cluster eigenstate;
- deterministic tie handling.

This is the next major bottleneck after correlation.

## 0.6 alpha — incremental local search

Goals:

- bordered/rank-one eigen updates for candidate variable moves;
- cache unchanged cluster objectives;
- batch ambiguity scoring;
- parallel candidate evaluation;
- exact verification before accepting approximate proposals.

## 0.7 beta — GPU optimization and calibration

Goals:

- tiled/shared-memory correlation kernel;
- measured device break-even model rather than a fixed heuristic;
- batched projections and reassignment;
- accelerator sufficient-statistics reductions where beneficial;
- real Apple-silicon and Windows/NVIDIA/AMD benchmark corpus;
- transfer time and compilation/startup included in measurements.

## 0.8 beta — native mixed-data preprocessing

Goals:

- Rust categorical dictionary encoding;
- numeric bin assignment;
- fold/bin/class aggregation;
- lookup transformation;
- reduced Python-object/string overhead;
- Arrow/Polars zero-copy investigation.

## 0.9 release candidate

- stable public constructors;
- serialized-state versioning;
- complete estimator checks;
- reproducible wheel/release pipeline;
- reference/native parity corpus;
- independent performance reproduction;
- API and mathematical specification freeze.

## 1.0

Requires:

- robust cross-platform wheels;
- stable default backend planner;
- documented numerical tolerances;
- validated binary/multiclass/regression/target-free behavior;
- documented CPU/GPU performance envelope;
- no unsupported universal speed claim.

## Post-1.0 research

- downstream-model-aware selection;
- stability/consensus clustering;
- supervised split objectives;
- monotonic optimal binning;
- sample weights/cost-sensitive targets;
- distributed sufficient statistics;
- online drift updates;
- learning from repeated model-development pipelines without contaminating validation.


## Performance prioritization rule

Further native work is benchmark-gated. Use `VarClusACE.timings_` on representative datasets and move the dominant stage first. After the 0.4.0a5 stabilization/toolchain refresh, the primary candidate is preprocessing sufficient-statistics and categorical/numeric coding; additional GPU surface area is secondary unless measurements show otherwise.
