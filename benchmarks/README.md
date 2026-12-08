# Benchmarks

The benchmark directory contains reproducible synthetic reference-engine measurements. It is not a leaderboard and does not establish a universal acceleration claim.

## Selected transform

`benchmark_selected_transform.py` fits the no-argument selector on 256 correlated features, then compares its `transform` against encoding all fitted features and slicing the selected columns. It checks exact output parity and reports both median times and their ratio. The default categorical case exercises Rust category assignment when the native extension is installed.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python benchmarks/benchmark_selected_transform.py --kind categorical
```

The high-redundancy shape normally selects one feature. Its speedup is specific to that selection rate and the recorded machine; `fit` is timed separately and is not included in the transform ratio.

## Run

```bash
python benchmarks/benchmark_mixed.py \
  --rows 100000 \
  --numeric 120 \
  --categorical 30 \
  --seed 42 \
  --output benchmarks/results/my_run.json
```

## Phase timings

`--phases` times preprocessing, eigendecomposition and split refinement separately, for `fast`, `balanced` and `exact`, at original widths 80, 240 and 500 (the historical shape is 20). One fifth of each width is categorical and the rest is numeric. Correlation is timed on both `clustering._safe_correlation` and `_backend._python_correlation`. The fit uses the latter when `backend=python`; `cluster_variables` does not call `_safe_correlation`. The clocks are absolute wall times and call counts. The command does not compute a speedup factor.

`preprocessing_seconds` is one `MixedDataEncoder.fit_transform` before the selector. The three clustering clocks are accumulated only inside the following `VarClusACE.fit_transform`. `selector_seconds` includes a second encoder fit plus clustering, so the phase clocks are not slices of `preprocessing_seconds`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python benchmarks/benchmark_mixed.py \
  --phases \
  --rows 10000 \
  --n-jobs 1 \
  --seed 42 \
  --output benchmarks/results/phase_timings_2026-12-07.json
```

## Required metadata

Every committed result should include:

- row and feature counts;
- data-generation seed;
- target type;
- missing/cardinality profile;
- encoded and selected shapes;
- preprocessing and selector wall time;
- throughput;
- peak RSS;
- Python and platform;
- `n_jobs`;
- package commit/version;
- actual resolved optimization and clustering quality in future schema revisions.

## Interpretation

Benchmark the complete fit/transform workflow, not only isolated kernels. Native or GPU results must include transfer, allocation, compilation/warm-up, and fallback behavior.

See [Performance documentation](../docs/PERFORMANCE.md) for complexity, current historical results, and acceptance gates.

## Eigenpair reuse

`benchmark_eigenpair_reuse.py` times `quality="exact"` on the current tree. The paired before/after record for that run and for the 500,000×20 mixed case is `results/eigenpair_reuse_2026-12-07.json`. Those numbers are one machine and one change. They are not a universal speedup.

## Rank-one trial moves

`benchmark_rank_one_moves.py` times the same exact search after trial moves update λ₁ with a rank-one bound. The paired record is `results/rank_one_move_2026-12-07.json`. It is one machine and one change, not a 100× result.

## Historical result files

The committed `mixed_100k_20_2026-12-06.json` and `mixed_500k_20_2026-12-06.json` files predate the 0.4 native/interactive execution planner and use the older 20-feature benchmark schema. They are retained only as historical evidence and must not be presented as current 0.4.0a4 performance.

New benchmark results must include `package_version`, `git_commit`, resolved execution policy, backend, stage timings, and a platform-correct memory metric.
