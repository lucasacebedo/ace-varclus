# Changelog

## Unreleased

## 0.4.0-alpha.2 — 2026-12-07

- Changed GPU execution from strict to resilient semantics: `backend="gpu"` now prefers GPU and automatically falls back to CPU instead of raising when acceleration is unavailable or fails.
- Added a Rust CPU fallback after GPU discovery, device, shader, transfer, storage-limit, or readback failures; NumPy remains the final CPU fallback if the native extension is unavailable or its CPU kernel fails.
- Hardened `gpu_info()` so adapter-discovery failures are reported as telemetry rather than estimator failures.
- Removed the next clustering bottleneck by computing only the largest one or two eigenpairs with LAPACK/EVR instead of a full dense eigendecomposition.
- Added a bounded spectral workspace that reuses leading eigenpairs across hierarchy scans and local-search proposals.
- Removed repeated submatrix and variance reconstruction from the per-variable refinement loop.
- Reused cluster eigenvalues directly for component variances and precomputed cluster sigmas for diagnostics.
- Added spectral parity and GPU-fallback regression tests.
- Added SciPy as an explicit runtime dependency because the clustering core now uses its partial symmetric eigensolver.


## 0.4.0-alpha.1 — 2026-12-07

- Added a PyO3/maturin native extension using Rust 2024.
- Added a parallel Rust CPU correlation kernel using Rayon.
- Added a real cross-platform GPU correlation kernel using wgpu compute shaders.
- Added Metal execution on supported macOS devices and DX12/Vulkan execution on supported Windows/Linux devices through wgpu.
- Added `backend="auto" | "python" | "rust" | "gpu"` to `VarClusACE`.
- Made native Rust CPU the default correlation path when the extension is installed.
- Added conservative automatic GPU dispatch for sufficiently large correlation workloads.
- Added strict GPU semantics: `backend="gpu"` raises if a usable hardware adapter is unavailable.
- Added backend/device telemetry to fitted estimators and diagnostics.
- Preserved the NumPy reference backend for parity testing and source-only fallback.
- No universal speedup claim is attached to this alpha; GPU break-even and end-to-end gains remain benchmark-gated.


### Documentation

- Added a complete documentation portal and MkDocs configuration.
- Added an implementation-level mathematical specification with exact formulas for binning, WOE, target means, multiclass encoding, clustering, diagnostics, and selection.
- Added full API, diagnostics, integration, edge-case, performance, validation, reproducibility, roadmap, glossary, FAQ, and worked-example documentation.
- Added an explicit implemented-versus-roadmap capability boundary.
- Expanded the research register and BibTeX references.
- Added strict documentation CI.
- Standardized every display equation on GitHub-compatible fenced `math` blocks.
- Pinned the MathJax 3.2.2 runtime and constrained the documentation dependency majors for reproducible builds.
- Raised the documentation stack to Material for MkDocs 9.8.2+ and PyMdown Extensions 11.0.1+.
- Added repository-wide mathematical-source normalization, local-link validation, and exact source-to-rendered equation parity checks.
- Added responsive and print-safe styling for long mathematical expressions.
- Replaced GitHub-blocked `\\operatorname{...}` uses with portable `\\mathrm{...}` notation and added a CI guard for forbidden GitHub math macros.

## 0.3.0-alpha.1 — 2026-12-07

- Made `quality="auto"` the default, using balanced refinement up to 256 active variables and fast refinement for wider datasets.
- Added conservative default screening for all-missing, constant, and categorical identifier-like variables without out-of-fold signal.
- Added a non-empty fallback when every input feature is degenerate.
- Added adaptive predictive weighting based on the reliability of fold-excluded gain.
- Added adaptive one-or-two representatives per cluster using the second eigenvalue and variance concentration.
- Added input-profile, screening-status, active-feature, dropped-feature, and per-cluster representative diagnostics.
- Added tests for default screening, all-degenerate fallback, adaptive representatives, target-free weighting, and screening opt-out.

## 0.2.0-alpha.2 — 2026-12-06

- Changed supervised feature quality to fold-excluded predictive gain instead of full-sample IV or mutual information.
- Retained information value and mutual information as descriptive diagnostics.
- Added safe target-free fallback for constant targets, single-class targets, and classes too rare for cross-fitting.
- Added regression tests for identifier leakage and degenerate targets.

## 0.2.0-alpha.1 — 2026-12-06

- Added automatic mixed numerical, categorical, boolean, datetime, and missing-value handling.
- Added cross-fitted regularized WOE for binary targets.
- Added one-vs-rest WOE for multiclass targets.
- Added cross-fitted smoothed target means for regression.
- Added target-free robust/frequency fallback.
- Added rare and unseen category handling.
- Added automatic bin-count and smoothing budgets.
- Added per-feature parallel preprocessing and subtractive sufficient-statistics cross-fitting.
- Added group-aware clustering so expanded multiclass encodings remain one logical original variable.
- Added `output="original"` for downstream models with native categorical handling.
- Added leakage, missing, high-cardinality, multiclass, regression, pipeline, and cloneability tests.
