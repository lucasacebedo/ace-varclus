# Mathematical specification

This is the implementation-level mathematical specification for `varclus-ace 0.4.0a5`. The specification is split into four auditable parts so formulas remain readable and can evolve independently. It describes the tested mathematical behavior independently of whether a supported operation is executed by the Python/NumPy reference path or the native Rust/GPU correlation path.

1. [Foundations, dispatch, type inference, binning, pooling, and target-free encoding](MATHEMATICS_FOUNDATIONS.md)
2. [Supervised binary, regression, and multiclass encodings](MATHEMATICS_SUPERVISED.md)
3. [Encoded-block collapse, screening, correlation, clustering, and structural diagnostics](MATHEMATICS_CLUSTERING.md)
4. [Predictive scoring, adaptive blending, representatives, output, safeguards, and complexity](MATHEMATICS_SELECTION.md)

## Scope and authority

These pages translate the formulas implemented in `src/varclus_ace` and the native correlation backend into mathematical notation. In a discrepancy, the tested source code is the operational behavior and the documentation must be corrected. Implemented Rust/GPU behavior is included where it changes execution semantics; unimplemented optimal-binning, streaming, distributed, or further native acceleration remains explicitly labelled as roadmap.
