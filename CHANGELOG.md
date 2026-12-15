# Changelog

## 0.5.0a4 - 2026-12-15

- Add an explicit one-bin OOF null model so sparse/degenerate training folds degrade to zero incremental signal instead of failing an entire dataset; missingness may still remain predictive as its own bin.
- Stabilize undersupported numeric bins by force-merging them with the adjacent bin that causes the smallest true IV loss, instead of discarding the entire non-monotonic candidate path.
- Expand native optimal-binning search to 16 bins in fast mode, 20 in balanced mode, and 32 in thorough mode; the additional search is performed on tiny prebin sufficient statistics and does not add another row scan.
- Lower the default optimal-screening threshold from 0.01 to 0.0025 so weak nonlinear signal is not discarded before the native engine can evaluate it.
- Make native-to-Python fallback observable through diagnostics (`binning_engine` and `native_error`) while preserving non-failing CPU fallback semantics.
- Restore full CI and OpenML-150 execution after the Rust handoff.
- Normalize both DataFrame and legacy dict returns from OpenML task listings so the deterministic 150-dataset manifest is version-tolerant.

## 0.5.0a3 - 2026-12-13

- Moved binary optimal numeric binning to a fully native Rust engine with a single per-feature sort reused across cross-validation folds.
- Replaced merge scoring with correct information-value loss and evaluates unconstrained, increasing-monotonic, and decreasing-monotonic candidate paths; OOF log-loss selects the stable representation.
- Moved generic binary WOE/target, multiclass one-vs-rest WOE, and regression target-mean fold encoders to Rust with safe Python reference fallbacks.
- Moved fitted numerical bin assignment used by transform to Rust.
- Preserved training-only fold statistics, smoothing, missing handling, minimum-bin/event/non-event guardrails, and non-failing fallback semantics.
- Added a reproducible 150-dataset real-data classification benchmark built from OpenML-CC18, the 2025 classification suite, and AutoML Benchmark classification tasks with dataset de-duplication.
- Added real-data head-to-head checks against fastbinning on comparable binary numerical features, plus the existing 1M-row microbenchmark as a performance gate.

## 0.5.0a2 - 2026-12-12

- Added a cheap cross-fitted quantile screening pass before supervised optimal numeric binning; weak numeric features stay on the fast quantile path instead of paying the full optimal-binning cost.
- Bounded the automatic optimal candidate grid to 2-8 finite bins, reducing repeated OOF candidate evaluation while preserving compact risk segmentation.
- Added minimum-bin-size, minimum-event, and minimum-non-event guardrails to reject unstable OOF partitions before model selection.
- Exposed screening and stability controls through both `MixedDataEncoder` and `VarClusACE`, with diagnostics showing whether a feature was screened.
- Removed duplicated feature detail blocks from the optimal-binning benchmark output.
- Added regression tests for fast-path screening, stability guardrails, and selector-to-preprocessor configuration propagation.

## 0.5.0a1 - 2026-12-09

- Supervised representative selection now combines cluster structure, existing OOF predictive quality, and sequential incremental residual contribution.
- Adds `complementarity_weight="auto"` and per-feature `incremental_score` diagnostics.
- Unsupervised selection keeps complementarity disabled.
- The incremental criterion is a low-cost approximation to conditional/complementary relevance; it does not claim to estimate full conditional mutual information.

## 0.4.0-alpha.5 — 2026-12-08

### Native kernels

- Moved numeric quantile binning, and the row assignment of categorical codes, to the Rust extension when it is installed. Categorical frequency ties stay with pandas `value_counts` and `sort_values`, which are not stable across builds. Observed literals are still prefixed before ranking. On the measurement machine both matched the pandas/NumPy reference. Categorical coding was about 4.0× faster at 200,000 rows and 8 levels, and about 2.3× at 4,000 levels. Numeric binning was about 2.8× faster at 200,000 rows and about 3.5× at 500,000 rows.
- Kept NumPy's BLAS Gram product for automatic correlation above 3,000 rows or 16 columns. Rust pair-dots were faster only on the tiny side of that cutoff and remain available with `backend="rust"`. A matrix-multiply Gram was slower than OpenBLAS on every recorded shape, so it is not used.
- Recorded the comparison in `benchmarks/results/native_kernels_2026-12-07.json`. The ratios are for that machine. They are not a universal speedup.

### Tests

- Froze the current `cluster_variables` Python-reference output (partition, $\lambda_1$, $\lambda_2$, `rs_own`, `rs_nearest`, and `variance_proportion`) in `tests/fixtures/cluster_variables_parity.json`.
- Recorded that `_safe_correlation` divides by $n$ and that the quartimax initializer evaluates 181 angles.
- Kept the alpha.4 restore of bounded ambiguous-move verification on `balanced`. On the frozen local-search matrix that search reaches the same partition as `exact`; `fast` stays on nearest-component reassignment.
- Replayed that frozen partition with `backend="auto"`, the correlation engine `VarClusACE()` selects. Rust pair-dots are used at or below 3,000 rows and 16 columns; NumPy BLAS is used above either limit. Every frozen matrix is inside the Rust limit, so the replay used Rust. The partition matched the Python-reference oracle, and the recorded diagnostics stayed inside the fixture tolerance. The oracle numbers were left unchanged.

### Added

- Optional centroid and principal components, correlation and covariance, a second-eigenvalue limit together with an explained-variance proportion, `max_clusters`, own and nearest $R^2$, and `score_observations` on the Python reference.
- `VarClusACE` defaults stay principal correlation with threshold 1. `transform` still returns selected columns.

### Documentation

- Documented the clustering options and the differences that remain: divisor $n$, the 181-angle grid, and the historical `max_clusters` threshold.

### Platform and dependency refresh

- Refreshed the complete dependency/toolchain baseline to the latest stable releases verified on 2026-12-08.
- Raised the supported Python baseline to 3.12 and expanded CI/wheel coverage through Python 3.15.
- Updated runtime minimums to NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, SciPy 1.18.1, and Joblib 1.6.0.
- Updated development tooling to maturin 1.16.0, pytest 9.2.0, pytest-cov 7.1.0, Ruff 0.17.6, mypy 2.4.1, build 1.6.1, and psutil 7.2.2.
- Updated Rust development to stable 1.100.1 while preserving crate MSRV 1.87; updated bytemuck 1.25.2, pollster 1.0.1, and Rayon 1.12.0 while retaining already-current PyO3 0.30.1, rust-numpy 0.30.0, and wgpu 31.0.1.
- Updated GitHub Actions to checkout 7.0.1, setup-python 7.1.0, upload-artifact 7.0.2, and maturin-action 1.51.0; pinned the dtolnay/rust-toolchain action to commit `df2a88e9fe4098bad09cb42c3dec7187f15861fc` and pass Rust 1.100.1/1.87.0 explicitly.
- Updated documentation rendering to PyMdown Extensions 13.1.2 and MathJax 4.1.3.
- Added Dependabot coverage for pip, Cargo, and GitHub Actions plus a pinned minimal Rust toolchain file; Clippy/rustfmt are provisioned explicitly only in the lint job to avoid redundant rustup downloads in packaging jobs.
- Added Python 3.12–3.15 × Linux/macOS/Windows CI coverage, an explicit Rust 1.87 MSRV check, and a Python 3.15 wheel smoke build.
- Hardened packaging validation: split CI dependency resolution from native packaging, test the actual release wheel on every Python/OS matrix cell, and select explicit manylinux Python interpreters for maturin-action.
- Added a dated dependency-baseline document and synchronized stale README/documentation statements with current hybrid native runtime behavior.
- Ruff 0.17.6 and rustfmt remain documented development tools; the release CI focuses on build/test/compile correctness plus Clippy, avoiding an unrelated repository-wide formatting rewrite during the dependency refresh.

### Notes for this alpha

- Described split controls with this library's names. The default remains principal-component correlation with second-eigenvalue threshold 1. The internal controls are `second_eigenvalue_active` and `second_eigenvalue_limit`.
- Rejected a native correlation whose buffer length does not match its shape, or whose dimensions overflow, before the kernel indexes it.
- Limited workflow tokens to read access, except the jobs that comment on a failed pull request.
- Recorded the eigenpair-reuse baseline by its commit. The benchmark asks `git` for this repository, not whatever directory the process inherited.
- Cleared the findings reported by the new Ruff check.
- Left clippy and rustfmt out of the toolchain file. The package build only needs the compiler, and installing those components again collides with binaries that are already present. The Rust CI job still installs clippy once, for the lint step.

## 0.4.0-alpha.4 — 2026-12-08

- Completed a repository-wide stabilization/debug pass after the interactive-performance changes.
- Removed discarded training-output materialization from `MixedDataEncoder.fit()`.
- Removed discarded selected-output materialization from `VarClusACE.fit()`.
- Added correlation-result shape and finiteness validation for accelerated backends.
- Fixed explicit Rust failure handling so the same failing native CPU kernel is not retried before NumPy fallback.
- Added forced-failure regression tests for Rust failure, non-finite native output, and GPU runtime failure with Rust CPU fallback.
- Added regression tests proving plain `fit()` does not execute discarded output transforms.
- Reconciled API/default documentation with the actual 0.4 execution planner and resilient GPU semantics.
- Corrected stale package-version references and malformed Markdown in the API reference.
- Made continuous multioutput target handling reachable and normalized `(n, 1)` targets to one dimension.
- Rejected `encoding="target"` for multiclass instead of silently executing multiclass WOE under the wrong requested mode.
- Prevented collisions between real categorical values and internal missing/rare sentinels while retaining transform compatibility with older alpha fitted states.
- Restored the rule that a newly observed missing category uses the unknown fallback rather than an existing rare bucket.
- Hardened integer/dtype/job/sample parameter validation and fixed NumPy-integer handling for bin counts and positional overrides.
- Restored the original balanced/thorough bin candidate grids and balanced ambiguous-move verification so the large-data fast path does not degrade explicit quality modes.
- Made regression diagnostics report OOF loss and baseline loss in consistent MSE units while preserving scale-free selection loss internally.
- Rejected empty training datasets early and made zero-row reference correlation deterministic.
- Removed a second full native input copy in the PyO3 bindings.
- Added GPU output-size overflow checks and validated buffers/workgroups against the actual created device limits.
- Replaced GPU size/index casts with checked integer conversions to satisfy clippy and make overflow behavior architecture-independent.
- Corrected benchmark version/commit metadata and cross-platform memory accounting; marked pre-0.4 result JSONs as historical.

## 0.4.0-alpha.3 — 2026-12-07

- Reworked automatic defaults for interactive experimentation: 100k-row and multi-million row-feature workloads now resolve to the single-candidate fast preprocessing path.
- Made `n_jobs=None` adaptive: large fits use all available CPU workers while small fits remain single-threaded.
- Reduced the selector's default numerical tuning sample from 250k to 50k rows and removed repeated full-column unique sorts from numerical bin planning.
- Replaced Python-generator categorical lookup with vectorized pandas mapping for fit and transform.
- Replaced temporary float64 column-stack materialization with direct allocation into the requested output dtype.
- Added deterministic correlation subsampling for large fits; the default planner bounds correlation pair-products while retaining at least 5,000 rows.
- Changed automatic clustering quality to `fast` for >=25k rows or >128 active variables.
- Vectorized cluster reassignment into two BLAS matrix-vector products and capped fast/balanced refinement iterations.
- Removed move-by-move exact eigenobjective verification from `balanced`; `exact` retains it explicitly.
- Replaced multiclass group SVD on n×q matrices with eigendecomposition of the small q×q covariance matrix.
- Avoided full float64 copies during representative-matrix screening and replaced sorted numerical uniqueness scans with hash-based uniqueness in input profiling.
- Added experiment-path telemetry and a 100k×150 default benchmark configuration.
- Added regression tests for auto fast-path selection, correlation sampling, parallelism, and vectorized block recovery.
- Reworked the Rust CPU correlation kernel to standardize/transcode columns once and then use contiguous upper-triangle dot products, removing repeated divisions and strided reads from the O(n p^2) loop.
- Added per-stage `timings_` telemetry so preprocessing, profiling, collapse, screening, clustering, selection, output slicing, and total fit latency are directly measurable on target hardware.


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
