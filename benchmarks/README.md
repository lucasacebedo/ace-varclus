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
