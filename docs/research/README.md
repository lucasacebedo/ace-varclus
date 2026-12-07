# Research and design register — snapshot 2026-12-07

This register records sources used to reason about target encoding, mixed-data representation, variable clustering, rotation, binning, estimator contracts, and numerical implementation.

The current algorithm is specified by the repository code and [Mathematical specification](../MATHEMATICAL_SPECIFICATION.md). References provide context and design evidence; citation does not imply exact algorithmic equivalence.

## Leakage-resistant target encoding

### Micci-Barreca (2001)

*A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification and Prediction Problems* introduced regularized target-statistic ideas for high-cardinality categorical variables.

Project relevance:

- motivates compact target-based representation;
- motivates shrinkage toward a global prior;
- highlights the instability of unregularized rare levels.

### Pargent, Pfisterer, Thomas, and Bischl (2022)

*Regularized target encoding outperforms traditional methods in supervised machine learning with high cardinality features*, DOI `10.1007/s00180-022-01207-6`.

Project relevance:

- empirical support for regularization;
- binary, multiclass, and regression comparison context;
- reinforces that high-cardinality encodings require validation rather than in-sample fit metrics.

### Prokhorenkova et al. (2018)

*CatBoost: unbiased boosting with categorical features*, NeurIPS 31, arXiv `1706.09516`.

Project relevance:

- ordered/out-of-sample target statistics as a leakage-control principle;
- evidence that using own-target information in categorical statistics can create prediction shift and overfitting.

### scikit-learn `TargetEncoder`

Official API and internal cross-fitting example.

Project relevance:

- public estimator behavior where `fit_transform(X, y)` intentionally differs from `fit(X, y).transform(X)`;
- pipeline-compatible cross-fitting contract;
- unknown/missing handling and feature-name conventions.

`varclus-ace` does not reuse scikit-learn's encoder internally; it follows a related leakage-resistant contract with WOE, multiclass WOE, and sufficient-statistics aggregation.

## Binning and WOE

### Navas-Palencia (2020)

*Optimal binning: mathematical programming formulation*, arXiv `2001.08025`.

Project relevance:

- rigorous formulation for binary, multiclass, and continuous targets;
- reference for future monotonic and constrained binning modes;
- supports the roadmap distinction between fast target-independent quantile bins and more expensive optimal binning.

The current implementation uses quantile candidates and does not implement mathematical-programming optimal binning.

## Variable clustering

### Chavent, Kuentz-Simonet, Liquet, and Saracco (2012)

*ClustOfVar: An R Package for the Clustering of Variables*, Journal of Statistical Software 50(13), DOI `10.18637/jss.v050.i13`, arXiv `1112.0295`.

Project relevance:

- variables grouped around synthetic first-component representations;
- homogeneity-based view of variable clustering;
- mixed-data variable-clustering context.

The current `varclus-ace` hierarchy is divisive and uses a second-eigenvalue split rule, quartimax-style two-axis initialization, reassignment, and a sum-of-leading-eigenvalues local objective. It is not the same algorithm as ClustOfVar.

### SAS PROC VARCLUS

SAS/STAT 15.1, The VARCLUS Procedure, is the external reference for disjoint variable clusters, centroid or principal components, correlation or covariance, `MAXEIGEN`, `PROPORTION`, and observation scoring.

Project relevance:

- names the options the current engine does not implement;
- supplies the stopping combination that must not be invented inside the core;
- does not, by itself, establish numerical agreement.

The current engine has no centroid, no covariance path, no `PROPORTION` stop, and no observation scoring. Its correlation divides by $n$. The written comparison is [PROC VARCLUS gap](../PROC_VARCLUS_GAP.md).

## Rotation and component interpretation

### Neuhaus and Wrigley (1954)

*Application of the Quartimax Method of Rotation to Thurstone's Primary Mental Abilities Study*, Psychometrika 19, DOI `10.1007/BF02289011`.

Project relevance:

- historical quartimax rotation context;
- motivation for maximizing row-wise concentration across two rotated axes.

### Kaiser (1958)

*The Varimax Criterion for Analytic Rotation in Factor Analysis*, Psychometrika 23, DOI `10.1007/BF02289233`.

Project relevance:

- broader orthogonal-rotation context and contrast with quartimax;
- terminology and interpretation of simple structure.

The current implementation performs a fixed-grid two-axis quartimax-style search on the first two eigenvectors. It does not implement general iterative orthomax rotation.

## Mixed-data alternatives

### Factor Analysis of Mixed Data / PCAMIX

Work by Pagès and related implementations combine PCA-style treatment of quantitative variables with correspondence-analysis treatment of qualitative variables.

### Audigier, Husson, and Josse (2016)

*A principal components method to impute missing values for mixed data*.

Project relevance:

- mixed-type latent representation;
- principled imputation context;
- alternative target-free design path.

### Gower dissimilarity and heterogeneous association matrices

These were considered for target-free mixed clustering. They are not the current default because the clustering engine requires a positive-semidefinite correlation-style matrix for eigenvalue-based operations. An arbitrary matrix assembled from heterogeneous pairwise associations is not automatically positive semidefinite.

## Numerical linear algebra

### Golub and Van Loan

*Matrix Computations*, 4th edition.

Project relevance:

- symmetric eigensystems;
- SVD;
- iterative eigenmethods;
- rank-one/bordered updates planned for native acceleration.

## Engineering contracts

Primary implementation references also include official documentation for:

- scikit-learn estimator development, pipelines, cross-validation, feature names, and target typing;
- NumPy `bincount`, quantiles, SVD, and symmetric eigendecomposition;
- pandas categorical/string and missing-value handling;
- Joblib parallel execution;
- PyO3 and maturin for the planned native extension.

## Design conclusions

1. Training target encodings must exclude each observation's own fold.
2. Full-sample IV/MI are descriptive and cannot substitute for OOF quality.
3. WOE is a binary-target specialization, not a universal representation.
4. Regularization and rare-level pooling are mandatory for high cardinality.
5. Target-independent quantile edges avoid target leakage through split discovery.
6. Original-feature grouping must survive multiclass/missing-indicator expansion.
7. Correlation/eigenvalue clustering requires one numerical vector per original feature.
8. Exact mathematical-programming binning belongs in an optional thorough mode, not the universal large-data default.
9. Selection representation and downstream-model representation can differ.
10. Native acceleration must preserve reference numerics and selection behavior before becoming default.

## Reproducibility policy for sources

- Third-party PDFs are not committed unless their license explicitly permits redistribution.
- Stable DOI, proceedings, official documentation, or arXiv links are recorded.
- `references.bib` contains citation metadata.
- Source snapshots should record access date when documentation behavior is version-sensitive.
