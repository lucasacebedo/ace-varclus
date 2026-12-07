# Benchmarks

The benchmark directory contains reproducible synthetic reference-engine measurements. It is not a leaderboard and does not establish a universal acceleration claim.

## Run

```bash
python benchmarks/benchmark_mixed.py \
  --rows 100000 \
  --numeric 12 \
  --categorical 8 \
  --n-jobs -1 \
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
