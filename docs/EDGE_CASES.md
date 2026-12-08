# Edge cases and failure behavior

This page documents current behavior for unusual but operationally important datasets.

## Missing target values

Missing `y` values are rejected:

```text
ValueError: Missing target values are not supported; filter or impute y first.
```

The package does not silently drop rows because row removal would have to be coordinated with `X`, groups, time indices, and downstream evaluation.

## One-class binary target

The encoder emits a `RuntimeWarning` and falls back to target-free preprocessing.

Fitted state records:

```python
encoder.requested_mode_  # usually "woe"
encoder.mode_           # "unsupervised"
encoder.fallback_reason_
```

Selector predictive weight becomes zero.

## Ultra-rare class

If the smallest class has one observation, stratified cross-fitting is impossible. The library falls back target-free rather than encoding the single event with its own target.

## Constant regression target

Variance at or below machine epsilon triggers target-free fallback.

## Non-finite regression target

`NaN` is rejected earlier as a missing target. Infinite continuous values trigger target-free fallback in the current internal validation.

## All-missing numeric variable

Supervised preprocessing produces a finite missing-bin encoding. Selector input profiling marks the feature `all_missing` and screens it by default.

If every feature is all missing, original index zero is retained as `fallback` so output width is non-zero.

## All-missing categorical variable

Missing becomes an explicit training category in preprocessing. Selector profiling still marks the original feature `all_missing` and screens it by default.

## Constant variable

A feature is screened if it has at most one observed unique input or its collapsed clustering representation has variance at most $10^{-12}$.

With `screening="none"`, constant features remain in clustering. The correlation routine sets diagonal values to one, so this mode is intended for parity/audit rather than default modeling.

## Unseen categorical level

- if a rare bucket exists, unseen ordinary levels map to it;
- otherwise they use the encoding-specific unknown fallback;
- unseen missing uses the fallback when missing was absent during fit.

## New numeric missing value

If a supervised numeric feature had no missing values during fit, a new missing value has no fitted missing bin and uses the unknown fallback:

- WOE: zero;
- binary target rate: global prior;
- regression: global mean;
- multiclass: zero vector.

## Infinite numeric values

Positive and negative infinity are treated as non-finite/missing.

## Duplicate DataFrame columns

Rejected during fit because name-based transform alignment and diagnostics would be ambiguous.

## Reordered DataFrame columns

For encoded transform, the preprocessor reorders the DataFrame to fitted feature order after verifying width and names.

For `output="original"`, selection is name-based and returns selected columns in fitted selection order.

## Extra transform columns

A transform DataFrame with a different total column count is rejected. The current contract requires an identical schema, not a permissive superset.

## Missing transform columns

Rejected with a list of fitted names that are absent.

## NumPy object arrays

Accepted if two-dimensional. pandas infers a common object dtype per constructed column. Explicit type overrides may be required when object values actually represent numeric variables.

## Numeric identifier

The automatic identifier rule is categorical-only. A numeric account identifier can remain active. Remove it before fitting or declare/model it intentionally.

## Categorical identifier with real signal

A near-unique categorical variable is screened only when OOF predictive gain is at most 0.001. A high-cardinality variable with validated signal remains active.

This is conservative but does not prove that the variable is causally legitimate or production-stable. Governance review remains necessary.

## Every variable screened

One fallback variable is retained. The downstream model may still have no useful signal; the guarantee is execution continuity, not predictive usefulness.

## One active feature

The clustering result is one singleton cluster with eigenvalues `(1, 0)`. That feature is selected.

## Two weakly correlated features

If the second eigenvalue remains below or equal to the split threshold, both can remain in one cluster. The adaptive representative policy may retain both when `eigenvalue_2 >= 0.75`.

## Multiclass expansion

A selected original variable contributes all one-vs-rest WOE columns. Therefore selected encoded width can be greater than selected original width.

## Target-free numeric missing indicator

One original feature can create two encoded columns. They are collapsed back to one clustering vector and are selected together as one original feature.

## SVD failure during group collapse

The implementation falls back to the row-wise mean of standardized encoded columns.

## Eigensolver sign changes

Eigenvectors are sign-indeterminate. Initial assignment uses absolute component correlations, making the split insensitive to sign. Reported loading signs can still differ across numerical libraries while representing the same component.

## Empty input width

The internal clustering core supports zero columns, but ordinary scikit-learn validation and downstream use generally require at least one feature. An empty original DataFrame is not a supported production case.

## Very wide data

`quality="auto"` switches to `fast` above 128 active variables or at 25,000 or more rows, but correlation memory still scales quadratically. There is no sparse or out-of-core correlation path yet.

## Very large row count

Quantile edges are estimated from at most `tuning_sample_size` finite values, but the encoded output is still materialized for every row. Memory can dominate before compute.

## Time and group leakage

Internal folds are shuffled and not group-aware. Use caution for panel, customer-history, and time-dependent datasets. See [scikit-learn integration](SCIKIT_LEARN_INTEGRATION.md#time-series-and-grouped-validation).
