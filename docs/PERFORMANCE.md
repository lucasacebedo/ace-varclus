# Preprocessing performance plan

## Current computational profile

For `n` rows, `p` variables, `F` cross-fitting folds, `B` bins, and `C` target classes:

- type inference and normalization: O(np);
- numerical quantile discovery: O(np) with bounded samples for quantile estimation;
- category factorization: O(np);
- sufficient-statistics aggregation: O(np);
- fold-excluded maps: O(pFBC);
- materializing encoded training data: O(npC) for multiclass and O(np) otherwise.

The implementation never constructs a one-hot matrix for categorical variables.

## Existing optimizations

1. Per-feature parallelism using joblib threads.
2. Vectorized `bincount` aggregation.
3. One global scan per candidate rather than one refit per fold.
4. Subtractive cross-fitting from sufficient statistics.
5. Bounded quantile samples for very large numerical columns.
6. Automatic reduction of the tuning budget from thorough to balanced to fast.
7. Float32 output by default, with float64 statistics.
8. Rare-level and category-count caps.

## Next Rust kernels

Port in this order:

1. categorical factorization and grouped counts;
2. numerical bin assignment;
3. fold/bin/class sufficient-statistics aggregation;
4. WOE/target-mean map generation;
5. encoded matrix materialization;
6. correlation matrix and spectral clustering kernels.

The first three are embarrassingly parallel and memory-bandwidth dominated. They should use contiguous integer codes, chunk-local histograms, parallel reduction, and reusable buffers.

## GPU decision

GPU execution should not be unconditional. For moderate datasets, host/device transfer and kernel launch can exceed the computation saved. `backend="auto"` will use an empirical break-even model based on rows, variables, bins, classes, device bandwidth, and whether the data is already resident on the device.

GPU candidates:

- batched numerical bin assignment;
- large categorical histograms after factorization;
- correlation matrix construction;
- batched candidate evaluation during clustering.

CPU remains the default for small and medium preprocessing jobs.

## Benchmark gates

Every optimization must report:

- end-to-end wall time;
- peak resident memory;
- preprocessing-only time;
- clustering-only time;
- backend actually used;
- numerical error relative to the Python reference;
- selected-feature agreement;
- downstream cross-validation score;
- stability across seeds/folds.

No acceleration claim is accepted from a kernel-only benchmark if data transfer, conversion, or tuning is excluded from the reported wall time.
