# Benchmarks

The benchmark directory contains reproducible synthetic reference-engine measurements. It is not a leaderboard and does not establish a universal acceleration claim.

## Run

```bash
python benchmarks/benchmark_mixed.py \
  --rows 100000 \
  --numeric 120 \
  --categorical 30 \
  --seed 42 \
  --output benchmarks/results/my_run.json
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

## Historical result files

The committed `mixed_100k_20_2026-12-06.json` and `mixed_500k_20_2026-12-06.json` files predate the 0.4 native/interactive execution planner and use the older 20-feature benchmark schema. They are retained only as historical evidence and must not be presented as current 0.4.0a4 performance.

New benchmark results must include `package_version`, `git_commit`, resolved execution policy, backend, stage timings, and a platform-correct memory metric.
