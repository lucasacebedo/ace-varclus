# Reproducibility and governance

## Sources of randomness

`random_state` controls:

- shuffled internal KFold/StratifiedKFold assignments;
- random subsampling used to estimate quantile edges when finite observations exceed `tuning_sample_size`.

Variable clustering itself is deterministic given the encoded matrix.

## Deterministic rerun checklist

Record:

- input data snapshot or immutable URI;
- row-order fingerprint;
- column order and dtypes;
- target label definition and positive class;
- package version;
- Git commit;
- Python version;
- NumPy, pandas, scikit-learn, and Joblib versions;
- operating system and architecture;
- BLAS/LAPACK implementation where exact numerical parity matters;
- all constructor parameters;
- `random_state`;
- selected features and diagnostic exports.

## Suggested dataset fingerprint

A governance workflow can store a cryptographic digest of schema and values. For example:

```python
import hashlib
import pandas as pd

schema = "\n".join(f"{name}:{dtype}" for name, dtype in X.dtypes.items())
value_hash = pd.util.hash_pandas_object(X, index=True).values.tobytes()
fingerprint = hashlib.sha256(schema.encode() + value_hash).hexdigest()
```

For large or protected data, store the digest rather than a copy in the model repository.

## Selection stability

A single fitted subset is not evidence of stability. Recommended evaluation:

1. place `VarClusACE` inside outer cross-validation;
2. collect `selected_features_` from each fold;
3. compute feature selection frequency;
4. compute pairwise Jaccard similarity;
5. compare cluster-level rather than only feature-level stability;
6. verify downstream performance uncertainty.

For fold subsets $A_r$ and $A_s$, Jaccard similarity is

```math
J(A_r,A_s)=\frac{|A_r\cap A_s|}{|A_r\cup A_s|}.
```

A low feature-level Jaccard can still be acceptable when folds choose interchangeable members of the same stable cluster.

## Leakage controls

- internal training encodings are cross-fitted;
- full mappings are used only for new-data transform;
- screening uses OOF predictive gain for identifier-like detection;
- final selector fitting must still occur inside external validation folds;
- time/group-aware internal folds are not yet implemented.

## Audit package

Store at minimum:

```text
input_profile.csv
encoding_diagnostics.csv
feature_diagnostics.csv
cluster_summary.csv
diagnostics.json
resolved_params.json
selected_features.json
environment.txt
data_fingerprint.txt
validation_results.json
```

## Model-risk considerations

### Event semantics

Explicitly document `positive_label`. Relying on sorted-label order can invert WOE interpretation.

### Categorical stability

Monitor:

- unseen-level rate;
- rare-bucket rate;
- missing rate;
- level concentration;
- WOE/target-mean drift;
- selected-feature stability.

### Numeric stability

Monitor:

- bin occupancy;
- missing-bin rate;
- out-of-range values;
- quantile-edge stability;
- encoded distribution drift.

### Cluster stability

Monitor:

- cluster membership changes;
- first/second eigenvalues;
- RS ratios;
- representative changes;
- correlation matrix drift.

## Versioning policy before 1.0

Alpha releases may change automatic thresholds and diagnostic schema. Pin exact versions in production experiments:

```text
varclus-ace==0.4.0a5
```

A future stable release should guarantee:

- semantic-versioned public constructor behavior;
- documented deprecation windows;
- serialized-state migration or explicit incompatibility errors;
- frozen diagnostic core columns;
- benchmark and numerical-parity release gates.

## Numerical reproducibility

Exact floating-point equality across BLAS/LAPACK implementations is not guaranteed. Compare:

- cluster partitions;
- selected feature sets;
- eigenvalues within tolerance;
- RS diagnostics within tolerance;
- transformed arrays within tolerance;
- downstream performance intervals.

Do not use eigenvector sign equality as a parity criterion.
