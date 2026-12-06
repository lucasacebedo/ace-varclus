# Research register — snapshot 2026-12-06

This directory records the sources used to design the mixed-data preprocessing layer. Third-party PDFs are not redistributed unless their license explicitly permits it.

## Leakage-resistant target encoding

- Scikit-learn, `TargetEncoder` API and internal cross-fitting example. The implementation establishes the expected `fit_transform` versus `fit().transform()` behavior, supports regression and classification, treats missing as a category, and uses prior values for unknown categories.
- Micci-Barreca, D. (2001), *A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems*.
- Pargent, F., Pfisterer, F., Thomas, J., and Bischl, B. (2022), *Regularized target encoding outperforms traditional methods in supervised machine learning with high cardinality features*, Computational Statistics 37, 2671–2692, DOI 10.1007/s00180-022-01207-6.
- Prokhorenkova, L. et al. (2018), *CatBoost: unbiased boosting with categorical features*, NeurIPS 31 / arXiv:1706.09516. The ordered-statistics construction is a key reference for preventing target leakage in categorical encodings.

## Optimal binning and WOE

- Navas-Palencia, G. (2020), *Optimal binning: mathematical programming formulation*, arXiv:2001.08025.
- OptBinning documentation: binary, multiclass, continuous targets; numerical/categorical variables; missing values; special codes; batch and stream transformations.

## Mixed-data alternatives

- Pagès, J., work on Factor Analysis of Mixed Data (FAMD), combining PCA-style treatment of quantitative variables with multiple correspondence analysis for qualitative variables.
- Audigier, V., Husson, F., and Josse, J. (2016), principal-component imputation for mixed data using FAMD.
- Gower-type mixed dissimilarity, PCAMIX, and pairwise association measures were considered as target-free alternatives. They are not the default because a heterogeneous association matrix is not automatically positive semidefinite and therefore cannot be inserted unchanged into an eigenvalue-driven variable-clustering objective.

## Engineering references

- Scikit-learn estimator, pipeline, feature-name, and target-encoding contracts.
- Maturin mixed Python/Rust package layout and dotted native-module configuration.
- PyO3 and rust-numpy release documentation for the planned native extension.

## Design conclusions

1. Cross-fitting is mandatory for supervised encodings used on training rows.
2. WOE is the binary-target specialization, not a universal encoding.
3. Regularization and rare-level pooling are required for high cardinality.
4. Exact optimal binning belongs in a thorough/shortlisted mode, not the universal large-data default.
5. Selection representation and downstream model representation can differ; this motivates `output="original"`.
