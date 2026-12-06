# Benchmarks

Run:

```bash
PYTHONPATH=src python benchmarks/benchmark_mixed.py \
  --rows 500000 --numeric 12 --categorical 8 --n-jobs -1
```

Reference measurements from the development container on 2026-12-06:

| Rows | Variables | Preprocessing | Full selector | Peak RSS |
|---:|---:|---:|---:|---:|
| 100,000 | 20 | 0.244 s | 0.259 s | 286 MB |
| 500,000 | 20 | 1.081 s | 1.194 s | 812 MB |

These are synthetic low-cardinality data, `optimization="fast"`, warm Python process, Linux x86-64, Python 3.13.5. They demonstrate near-linear scaling of the sufficient-statistics path; they are not universal performance claims. Raw JSON is retained in `benchmarks/results/`.
