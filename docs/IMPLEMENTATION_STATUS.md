# Implementation status

Version documented: **0.4.0a1**.

This page is the authoritative boundary between current behavior and future intent.

## Implemented and exercised by tests

- scikit-learn-compatible `MixedDataEncoder` and `VarClusACE`;
- mixed numeric, categorical, boolean, datetime, missing, rare, and unseen values;
- leakage-resistant cross-fitted WOE/target encodings;
- target-free robust/frequency fallback;
- screening, divisive variable clustering, adaptive ranking, and diagnostics;
- `backend="auto" | "python" | "rust" | "gpu"`;
- PyO3/maturin native Python extension;
- Rust 2024 native core;
- Rayon-parallel CPU correlation;
- upper-triangular Rust correlation evaluation followed by symmetric mirroring;
- wgpu compute-shader correlation kernel;
- hardware-adapter discovery through wgpu;
- resilient GPU preference with automatic Rust/NumPy CPU fallback;
- conservative automatic CPU/GPU break-even policy;
- backend, device, and fallback telemetry;
- NumPy reference backend for parity testing and fallback;
- source builds and wheel workflows for macOS, Windows, and Linux;
- Python 3.10 and 3.13 cross-platform CI.

## Backend behavior

The normal API remains:

```python
selector = VarClusACE()
```

With `backend="auto"`:

1. if the native extension is unavailable, the NumPy reference backend is used;
2. if native code is available and the correlation workload is below the current GPU threshold, Rust CPU is used without probing the GPU;
3. above the threshold, the runtime probes a high-performance adapter;
4. a real hardware adapter can execute the wgpu kernel;
5. a GPU error under automatic mode falls back to Rust CPU and records the reason.

`backend="gpu"` is strict. It raises when a non-CPU hardware adapter cannot be used.

The alpha break-even heuristic is deliberately conservative and is not a permanent public threshold.

## GPU portability

The GPU implementation is written once in WGSL/wgpu. Depending on the platform and installed drivers, wgpu can map it to platform graphics/compute backends such as Metal, Direct3D 12, or Vulkan.

Compilation of the GPU code is part of CI. Runtime GPU correctness/performance must additionally be validated on machines exposing real hardware adapters; ordinary hosted CPU CI is not evidence of GPU speed.

## Implemented but still Python

The following expensive stages have not yet moved to Rust:

- categorical dictionary encoding;
- numeric bin assignment;
- fold/bin/class sufficient-statistics aggregation;
- lookup transformation;
- group-collapse SVD;
- eigendecomposition;
- quartimax;
- local-search eigen updates.

Consequently, 0.4 accelerates the dense correlation stage, not the entire pipeline.

## Not the same as PROC VARCLUS

The clustering engine is principal-component correlation clustering. It does not implement SAS PROC VARCLUS. In particular, `main` has:

- no centroid component;
- no covariance matrix path;
- no `PROPORTION` stopping rule (`variance_proportion` is reported, and the selector may read it when choosing a second representative);
- no observation scoring of cluster components.

`_safe_correlation`, and the Python reference `_python_correlation` used by `cluster_variables(..., backend="python")`, divide the standardized Gram matrix by $n$. The SAS default divisor is `VARDEF=DF` ($n-1$). Those divisors are not asserted to be interchangeable. The frozen comparison is [PROC VARCLUS gap](PROC_VARCLUS_GAP.md).

## Important boundaries

- `y` is one-dimensional;
- group/time-aware internal cross-fitting is not yet implemented;
- encoded output is dense;
- numeric identifiers are not automatically screened;
- GPU correlation currently uses float32 on device and returns a float64 matrix to the clustering layer;
- Rust CPU correlation uses float64;
- exact backend thresholds and telemetry schema remain alpha contracts;
- no universal 10× or 1,000× speedup is claimed.

## Next bottleneck

After native correlation, repeated eigensystem calculations and local-search proposals become the principal wide-data clustering bottleneck. The next native work therefore targets top-two eigenpairs, warm starts, cached eigenstate, and batched candidate evaluation rather than adding more GPU surface area prematurely.

See [Performance](PERFORMANCE.md) and [Roadmap](ROADMAP.md).
