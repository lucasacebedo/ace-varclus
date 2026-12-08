# varclus-ace documentation

`varclus-ace` is a scikit-learn-compatible transformer for automatic preprocessing, variable clustering, and feature preselection on mixed tabular data.

The preferred production interface is deliberately small:

```python
from varclus_ace import VarClusACE

selector = VarClusACE()
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)
```

The no-argument constructor automatically resolves data types, missing-value treatment, leakage-resistant supervised encodings, screening, clustering effort, predictive weighting, and the number of representatives retained from each cluster.

## Documentation map

| Document | Purpose |
|---|---|
| [Getting started](GETTING_STARTED.md) | Installation, first pipeline, classification, regression, multiclass, and target-free use. |
| [Architecture](ARCHITECTURE.md) | Modules, execution lifecycle, data spaces, and fit/transform contracts. |
| [Implementation status](IMPLEMENTATION_STATUS.md) | What exists in `0.4.0a5`, what is experimental, and what remains roadmap. |
| [Mathematical specification](MATHEMATICAL_SPECIFICATION.md) | Complete notation and formulas implemented by the current reference engine. |
| [Mixed-data preprocessing](PREPROCESSING.md) | Type inference, binning, WOE, target means, missing values, rare levels, and cross-fitting. |
| [Variable clustering](VARIABLE_CLUSTERING.md) | Correlation matrix, eigensystems, quartimax split, reassignment, local search, and diagnostics. |
| [Clustering options](CLUSTERING_OPTIONS.md) | Frozen default path, plus optional centroid, covariance, proportion, and scoring. |
| [Automatic defaults](AUTO_DEFAULTS.md) | Exact thresholds and adaptive policies used by `VarClusACE()`. |
| [API reference](API_REFERENCE.md) | Constructors, parameters, methods, learned attributes, shapes, and exceptions. |
| [Diagnostics](DIAGNOSTICS.md) | Interpretation of every public diagnostic table and fitted attribute. |
| [scikit-learn integration](SCIKIT_LEARN_INTEGRATION.md) | Pipelines, cross-validation, hyperparameter search, leakage control, and output modes. |
| [Edge cases](EDGE_CASES.md) | Degenerate targets, all-missing columns, unseen levels, constants, identifiers, and schema errors. |
| [Performance](PERFORMANCE.md) | Complexity, memory, bottlenecks, benchmark protocol, and native-acceleration roadmap. |
| [Validation](VALIDATION.md) | Current tests, invariants, parity requirements, and release gates. |
| [Dependency baseline](DEPENDENCIES.md) | Verified December 2026 runtime, Rust, documentation, and CI toolchain versions. |
| [150-variable example](EXAMPLE_150_VARIABLES.md) | Fully worked hypothetical result with 150 original variables. |
| [Reproducibility](REPRODUCIBILITY.md) | Randomness, determinism, versioning, environment capture, and audit evidence. |
| [Roadmap](ROADMAP.md) | Alpha-to-1.0 plan, Rust/GPU milestones, and acceptance criteria. |
| [Glossary](GLOSSARY.md) | Definitions of the statistical and implementation terms used throughout the project. |
| [FAQ](FAQ.md) | Operational answers and common modeling decisions. |
| [Research register](research/README.md) | Papers, documentation, and design references. |
| [Source links](research/SOURCES.md) | Stable links and access register for consulted sources. |
| [Resumen en español](README_ES.md) | Spanish overview and reading guide. |

## Three distinct feature spaces

Many apparent contradictions disappear once the three spaces used by the library are separated.

1. **Original-feature space**: the input columns supplied by the user. `get_support()` and `selected_features_` refer to this space.
2. **Encoded-column space**: the numerical columns produced by `MixedDataEncoder`. A multiclass target can create one encoded column per class and original feature. `selected_encoded_features_` refers to this space.
3. **Clustering-representation space**: exactly one numerical vector per original feature. Multi-output encoded blocks are collapsed to their first principal component from the standardized block covariance eigensystem before clustering.

The selector clusters and screens in original-feature space, even when the internal supervised encoding expands the design matrix.

## Truth labels used in this documentation

Every technical statement is intended to fall into one of four categories:

- **Implemented**: present in the current `main` branch and covered by tests or direct code inspection.
- **Default policy**: implemented behavior selected automatically when the corresponding parameter is `"auto"`.
- **Experimental**: implemented but not yet guaranteed stable across minor alpha releases.
- **Roadmap**: planned work that must not be interpreted as available functionality.

The current package combines Python/NumPy/SciPy orchestration with a PyO3/Rust native correlation backend and a wgpu GPU correlation path. Mixed-data preprocessing, spectral orchestration, and selection logic remain primarily Python/NumPy/SciPy.
