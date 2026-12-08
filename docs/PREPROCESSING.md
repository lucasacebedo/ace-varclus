# Mixed-data preprocessing

`MixedDataEncoder` converts every original input variable into one or more finite numerical columns while preserving a mapping back to the original schema. The same component is used internally by `VarClusACE` and can also be used independently.

## Public contract

```python
from varclus_ace import MixedDataEncoder

encoder = MixedDataEncoder()
X_train_encoded = encoder.fit_transform(X_train, y_train)
X_test_encoded = encoder.transform(X_test)
```

`fit_transform` and `fit(...).transform(...)` intentionally differ in supervised mode. Training rows use cross-fitted encodings; new rows use mappings fitted on all training data.

## Processing order

1. Validate a two-dimensional input and unique DataFrame column names.
2. Convert arrays to a DataFrame with synthetic names `x0`, `x1`, ... when necessary.
3. Validate and classify the target.
4. Fall back to target-free mode if cross-fitting is statistically unsafe.
5. Infer or override each feature kind.
6. Resolve optimization budget from $n\times p$.
7. Process original features independently through Joblib threads.
8. Concatenate dense output blocks and record `feature_groups_`.

## Type inference

Explicit `categorical_features` and `numerical_features` overrides take precedence. An overlap is an error.

Automatic rules:

- datetime dtype: datetime;
- object, pandas category, boolean, or string: categorical;
- numeric: numerical unless a low-cardinality integer satisfies the automatic categorical rule;
- all other dtypes: categorical.

Low-cardinality integer inference is conservative. See the exact threshold in [Mathematical specification](MATHEMATICS_FOUNDATIONS.md#4-automatic-feature-type-inference).

## Numeric and datetime variables

### Supervised mode

Numeric values are converted to finite `float64`; datetimes are converted to days. Candidate quantile bin counts depend on the resolved optimization budget. Missing and infinite values observed during fit receive an explicit bin.

Each binning candidate is encoded with every candidate smoothing value. The combination minimizing out-of-fold loss plus a small bin-complexity penalty is retained.

### Target-free mode

Finite values are centered at the median and divided by IQR, then standard deviation, then one as successive fallbacks. Missing values are replaced by the median in the encoded representation. A missing indicator is added automatically when missing values occur.

## Categorical variables

Categorical values are converted to pandas string values and every observed literal is internally prefixed before bin lookup. Training missing values use the internal token `__ACE_MISSING__`, so user literals such as `__ACE_MISSING__` or `__ACE_RARE__` remain ordinary distinct categories and cannot collide with internal sentinels.

Rare pooling uses both an absolute and relative threshold:

```text
minimum count = max(min_category_count,
                    ceil(rare_category_fraction * n_rows))
```

The encoder retains at most `max_categories - 1` explicit levels, preserving the missing level when observed. Remaining levels are grouped into `__ACE_RARE__`.

### Unseen values

Transform-time behavior depends on fit-time state:

- a known value uses its fitted bin;
- an unseen ordinary category uses the rare bin if one was created;
- otherwise it uses the encoding-specific unknown fallback;
- a newly occurring missing value uses the unknown fallback if missing was not seen during fit.

This distinction matters: an unseen category is not always neutral when a trained rare bucket exists.

## Binary classification

Default mode: `woe`.

For each numeric bin or categorical level, the encoder computes event and non-event distributions excluding the observation's validation fold. Additive smoothing avoids infinite log ratios. WOE values are clipped to `[-woe_clip, +woe_clip]`.

Alternative mode:

```python
MixedDataEncoder(encoding="target")
```

This emits smoothed event rates rather than WOE.

Diagnostics include:

- out-of-fold log loss;
- prior-only baseline log loss;
- relative predictive gain;
- full-sample Information Value;
- selected smoothing;
- bin count;
- missing-bin indicator.

Information Value does not drive feature selection because a near-unique random identifier can have high in-sample IV and zero out-of-fold value.

## Multiclass classification

Use `encoding="auto"` or `encoding="multiclass_woe"`. `encoding="target"` is rejected for multiclass targets until a true multiclass target-rate encoder is implemented.

Each original feature produces one column per class:

```text
feature__woe_classA
feature__woe_classB
...
```

Each column is a one-vs-rest WOE. Quality is measured by out-of-fold multiclass cross entropy relative to class-prior cross entropy. Full-sample mutual information is reported descriptively.

All class-specific columns share the same original-feature group identifier, so selection remains at original-variable level.

## Regression

Each bin or level is replaced with a cross-fitted smoothed target mean. The prior is the training-fold mean. Quality is the reduction in out-of-fold mean squared error relative to a fold-prior-only predictor.

Unknown values receive the global training mean after fit.

## Target-free mode

Target-free mode is used when `y` is absent or unsafe for supervised cross-fitting.

- numeric/datetime: robust scaling, optional missing indicator;
- categorical: add-one smoothed log frequency;
- quality: variance for robust numeric output, entropy for categorical output.

The selector sets predictive weight to zero in this mode.

## Safe fallback conditions

Supervised preprocessing emits a `RuntimeWarning` and continues target-free when:

- classification has one class;
- the smallest class has fewer than two observations;
- regression has no variation;
- regression contains non-finite values;
- fewer than two usable observations exist.

Inspect:

```python
encoder.requested_mode_
encoder.mode_
encoder.fallback_reason_
```

## Optimization budgets

`optimization="auto"` resolves from

```text
work = n_rows * n_original_features
```

- `n_rows >= 50,000` or `work >= 2,000,000`: `fast`;
- `work >= 250,000`: `balanced`;
- otherwise: `thorough`.

This affects candidate bin counts and smoothing values, not the cross-fitting principle.

## Output shapes

Let $p$ be original variables and $C$ target classes.

| Mode | Typical encoded width |
|---|---:|
| Binary WOE | $p$ |
| Binary target rate | $p$ |
| Regression target mean | $p$ |
| Multiclass WOE | $pC$ |
| Target-free categorical | one per original categorical feature |
| Target-free numeric | one, or two with a missing indicator |

The actual width is available through `get_feature_names_out()`.

## Independent use versus selector use

Use `MixedDataEncoder` directly when the goal is encoding only. Use `VarClusACE` when the goal includes redundancy clustering and automatic preselection.

```python
# Encoding only
encoder = MixedDataEncoder()
Z = encoder.fit_transform(X, y)

# Encoding + clustering + selection
selector = VarClusACE()
Z_selected = selector.fit_transform(X, y)
```

## Current limitations

- dense output only;
- no sample weights;
- no grouped/time-aware folds;
- no partial fit;
- no monotonic binning;
- continuous multioutput regression is reduced to the first target rather than modeled jointly;
- native Rust/GPU acceleration currently applies to correlation/clustering, not the preprocessing sufficient-statistics kernels.
