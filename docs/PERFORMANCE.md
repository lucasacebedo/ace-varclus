# Performance, complexity, and acceleration plan

## Scope

Version 0.4.0a3 adds an experiment-first execution planner on top of the Rust/GPU correlation engine, resilient fallback, and partial spectral solver. Preprocessing and local-search control flow remain primarily Python/NumPy. This document distinguishes measured behavior, analytical complexity, bottlenecks, and roadmap targets.

## Performance model by stage

Let:

- $n$: rows;
- $p$: original variables;
- $q$: encoded columns;
- $p_a$: active variables after screening;
- $K$: cross-fitting folds;
- $B$: average bins/levels;
- $C$: classes;
- $a_B$: average numerical bin candidates;
- $a_\alpha$: smoothing candidates.

## 1. Schema and type inference

DataFrame inspection and simple profiling are approximately

```math
O(np)
```

for value scans, with pandas allocation overhead depending on input dtypes.

## 2. Numerical binning

Quantile estimation for a feature uses at most `tuning_sample_size` finite values. Exact NumPy quantiles are generally sorting/selection dominated. Across candidates, bin assignment is approximately

```math
O(n a_B)
```

per numerical feature, because each candidate performs a `searchsorted` pass after edge construction.

Current optimization opportunity: reuse nested quantile partitions and avoid repeated code arrays across candidate bin counts.

## 3. Categorical factorization

Current pandas string conversion, `value_counts`, mapping construction, and Python-level `fromiter` lookup are approximately

```math
O(n)
```

per categorical variable, but constant factors can dominate for high-cardinality strings.

This is a prime Rust target: dictionary encode once, aggregate integer codes, and avoid repeated Python string-object handling.

## 4. Cross-fitted sufficient statistics

For one fixed code vector, `np.bincount` builds fold/bin/class aggregates in one pass.

- binary/regression: approximately $O(n)$ per candidate;
- multiclass: approximately $O(n + KBC)$ per candidate;
- memory for statistics: $O(KB)$ or $O(KBC)$.

Cross-fitting does not refit a model $K$ times. Training statistics are obtained by global-minus-fold subtraction.

## 5. Candidate search

The row-scan component is approximately

```math
O\left(np\,a_B\right)
```

for numerical variables because fold/bin counts are built once per binning candidate, not once per smoothing value. The smoothing search then performs small fold/bin/class matrix operations of approximately

```math
O\left(p\,a_Ba_\alpha KBC\right).
```

For categorical variables, factorization and sufficient-statistics aggregation are approximately $O(np)$, followed by roughly $O(p\,a_\alpha KBC)$ matrix work.

Joblib threads parallelize original variables. Speedup is limited by:

- memory bandwidth;
- pandas/string work under the GIL;
- NumPy thread pools underneath Joblib;
- number and width of features;
- nested parallelism.

## 6. Dense encoded matrix

Materializing the output costs

```math
O(nq)
```

time and memory. With default `float32`, raw payload is approximately

```math
4nq\text{ bytes},
```

excluding temporary arrays and object/string input storage.

For multiclass targets, $q$ can approach $pC$. Dense materialization can become the dominant memory cost even when aggregation is fast.

## 7. Collapsing feature groups

Single-column groups are copied. A block with $q_j>1$ is standardized and decomposed by SVD. Since $q_j$ is usually the class count or two columns, cost is approximately

```math
O(nq_j^2)
```

per multi-output feature, normally small relative to full correlation construction.

## 8. Screening and profiling

Input profiling and variance checks are approximately $O(np)$. Their main performance benefit is reducing $p_a$ before the quadratic correlation stage.

## 9. Correlation matrix

The dense correlation matrix costs

```math
O(np_a^2)
```

time and

```math
O(p_a^2)
```

memory.

This becomes dominant for wide datasets. Screening 20% of features reduces correlation multiplication work to roughly $0.8^2=64\%$ of the original and correlation storage to the same fraction.

## 10. Eigensolvers and hierarchy

A dense symmetric eigendecomposition of an $m\times m$ cluster matrix is nominally

```math
O(m^3).
```

The hierarchy still solves changing cluster submatrices, but 0.4.0a3 caches repeated leading/top-two eigenpairs, avoids full-spectrum work, and uses vectorized reassignment. Eigenpairs are used to:

- find the largest second eigenvalue;
- generate splits;
- reassign variables;
- evaluate local moves;
- produce diagnostics.

For balanced splits, the sum of cubic cluster costs over a hierarchy is much better than repeatedly decomposing the full matrix. Pathological unbalanced splits and repeated local-search proposals can nevertheless drive the reference implementation toward very high polynomial cost.

## 11. Local search

A local move recomputes leading eigenpairs for two candidate clusters. `balanced` restricts evaluation to approximately $2\sqrt{m}$ ambiguous variables; `exact` evaluates all legal moves.

Expected ordering:

```text
fast < balanced <<< exact
```

but exact ratios depend strongly on cluster sizes and convergence.

## 12. Output slicing

Returning selected encoded columns is $O(nq_s)$ and creates a dense copy through NumPy advanced indexing, where $q_s$ is selected encoded width.

## Historical synthetic benchmark records

The repository contains two reference-engine benchmark JSON files generated on:

```text
Python:   3.13.5
Platform: Linux 6.18.64 x86_64, glibc 2.41
Features: 12 numeric + 8 categorical
Mode:     optimization="fast", n_jobs=-1
Data:     synthetic binary target with 3% missing
Date:     2026-12-06
```

| Rows | Preprocessing | Full selector | Throughput | Peak RSS |
|---:|---:|---:|---:|---:|
| 100,000 | 0.244 s | 0.259 s | 8.19 million row-features/s | 285.8 MB |
| 500,000 | 1.081 s | 1.194 s | 9.25 million row-features/s | 811.9 MB |

These measurements are useful only as historical regression baselines for that synthetic shape and machine. The historical 500,000 by 20 JSON does not show a factor of about 100×. They do not establish:

- performance on 150 or 10,000 variables;
- categorical-string worst cases;
- multiclass expansion cost;
- Rust/GPU acceleration;
- downstream training speedup;
- a universal 10×, 100×, or 1,000× claim.

## 100× publication gate

No measured workload supports a factor of about 100×. A factor near 100× is published only for one named workload, with a phase breakdown, partition and R² parity, and machine metadata.

Eigenpair reuse, measured on [pull request 12](https://github.com/lucasacebedo/ace-varclus/pull/12), is about 1× and sometimes slightly slower. The 500,000 by 20 selector moved from 1.431 s to 1.533 s.

The rank-one bound, measured on [pull request 13](https://github.com/lucasacebedo/ace-varclus/pull/13), has a best median of about 2.7× on exact, for 400 rows by 200 columns, from 2.554 s to 0.940 s. The partition was unchanged.

Native kernels, measured on [pull request 14](https://github.com/lucasacebedo/ace-varclus/pull/14), reach about 3.4× on categorical codes and about 3.5× on numeric binning. The Gram product stays with NumPy BLAS except on tiny matrices. At 500,000 by 20, NumPy takes 0.091 s and Rust takes 0.139 s.

The historical 500,000 by 20 JSON in the table above does not show 100×.

## Benchmark command

```bash
python benchmarks/benchmark_mixed.py \
  --rows 100000 \
  --numeric 12 \
  --categorical 8 \
  --n-jobs -1 \
  --seed 42 \
  --output benchmarks/results/my_run.json
```

## Recommended benchmark matrix

A serious release benchmark should vary:

- rows: $10^4$, $10^5$, $10^6$, $10^7$;
- original width: 20, 100, 500, 2,000, 10,000;
- numeric/categorical mix;
- category cardinality and string length;
- missing rates;
- binary, multiclass, regression, and target-free modes;
- cluster structures from highly redundant to nearly independent;
- `fast`, `balanced`, and `exact`;
- one core, all cores, and nested-CV environments;
- RAM limit and out-of-memory behavior.

Every result should report wall time, CPU time, peak RSS, output width, selected width, actual resolved policies, and numerical/selection parity.

## 0.4 native correlation implementation

The Rust CPU path computes means/scales in parallel with Rayon and evaluates only the upper triangle of the symmetric correlation matrix before mirroring it. Calculations remain float64.

The GPU path sends a contiguous float32 clustering matrix to a wgpu storage buffer. A WGSL compute shader evaluates correlation pairs, writes the dense matrix, and reads it back before the Python clustering hierarchy continues.

The automatic planner deliberately avoids device discovery for small workloads. The initial alpha GPU gate is:

```math
p_a \ge 48
\quad\text{and}\quad
n p_a^2 \ge 50{,}000{,}000.
```

This is a safety heuristic, not a measured universal optimum. It will be replaced by hardware-calibrated break-even data.

## Bottleneck-removal sequence

### Phase 1: profile and avoid work

- screen degenerate variables before correlation;
- cache categorical factorization;
- reuse numeric codes across smoothing candidates;
- reuse nested quantile partitions;
- avoid dense encoded columns that are not needed for clustering or final output;
- separate tuning sample from full transformation pass.

### Phase 2: Rust CPU kernels — started in 0.4

Highest-priority kernels:

1. category dictionary encoding;
2. quantile/bin assignment;
3. fold/bin/class aggregation;
4. lookup transformation;
5. fused centering/scaling/correlation — **native correlation implemented in 0.4**;
6. top-two eigenpairs and leading-eigenpair updates.

Expected benefits come from lower Python overhead, predictable memory layout, SIMD, thread control, and fewer temporary allocations.

### Phase 3: algorithmic eigensolver improvements — expanded in 0.4.0a3

- compute only the first two eigenpairs — **implemented with LAPACK EVR subset solves**;
- cache repeated leading/top-two eigenpairs during hierarchy and local search — **implemented with a bounded spectral workspace**;
- avoid repeated submatrix/variance construction in per-variable scoring — **implemented**;
- warm-start child clusters from parent eigenvectors;
- use block power, Lanczos, or LOBPCG methods;
- update leading eigenpairs after single-variable moves using bordered/rank-one methods;
- cache unchanged cluster objectives;
- batch candidate scoring before exact verification.

These improvements are more important than simply moving a full dense eigendecomposition to faster hardware.

### Phase 4: GPU/accelerator path — started early in 0.4

Potential accelerator kernels:

- large dense correlation / pairwise kernel — **initial wgpu implementation in 0.4**;
- batched sufficient-statistics reductions;
- batched projection/reassignment;
- batched small/medium eigenproblems;
- speculative move scoring.

A device planner keeps small problems on CPU and uses GPU only beyond measured break-even points. Explicit `backend="gpu"` is a preference, not a failure mode: if the GPU is unavailable or execution fails, the library records the reason and falls back to Rust CPU, then NumPy CPU if needed.

### Phase 5: memory and streaming

- Arrow/Polars zero-copy inputs;
- chunked sufficient-statistics aggregation;
- streaming transform;
- tiled correlation;
- memory-mapped or blocked matrices;
- optional sparse output for suitable encodings.

## What would justify a 1,000× result

A 1,000× speedup is plausible only for selected workloads where the baseline performs massive repeated Python/eigendecomposition work and the optimized implementation simultaneously:

- reduces algorithmic work by orders of magnitude;
- parallelizes across cores/device units;
- fuses memory passes;
- reuses sufficient statistics and eigenstate;
- avoids host-device transfers;
- measures end-to-end wall time against a clearly defined baseline.

The project must never present the target as a universal property. Claims require reproducible scripts, raw outputs, hardware metadata, numerical parity, and predictive-quality checks.

## Performance acceptance gates

Before stronger native/GPU performance claims or additional accelerated stages become default:

1. encoded values agree with the reference within documented tolerance;
2. cluster partitions and selected variables meet parity criteria;
3. no material predictive degradation appears across benchmark datasets;
4. end-to-end wall time improves at relevant shapes;
5. peak memory is measured;
6. backend selection is observable;
7. CPU fallback is correct;
8. CI covers macOS and Windows wheel installation.


## 0.4.0a3 interactive fast path

Automatic preprocessing resolves to `fast` at 50,000+ rows or 2,000,000+ row-features, `balanced` from 250,000 row-features, and `thorough` only below that. Large fits with `n_jobs=None` use all available CPU workers.

For clustering, `quality="auto"` resolves to `fast` at 25,000+ rows or more than 128 active variables. Large correlation problems use a deterministic structural sample:

```text
sample_rows = clamp(150,000,000 / p^2, 5,000, 25,000)
```

bounded by the available rows. WOE/target statistics and final transforms still use all rows.

Cluster reassignment now scores every variable with two matrix-vector products. Fast mode is capped at four rounds, balanced at ten, and only explicit exact mode performs move-by-move objective verification. Multiclass group collapse diagonalizes q×q covariance instead of SVD on n×q data.

These changes target interactive end-to-end latency. A factor near 100× is published only under the 100× publication gate: one named workload, with a phase breakdown, partition and R² parity, and machine metadata.
