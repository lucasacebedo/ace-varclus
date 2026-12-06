# Mixed-data preprocessing design

## Decision

The library does not force literal WOE on every target type. WOE is defined naturally for a binary event/non-event target. Applying the same scalar formula to regression or an unordered multiclass target introduces arbitrary choices and can destroy information.

`encoding="auto"` therefore resolves as follows:

1. Binary target: regularized WOE.
2. Multiclass target: one-vs-rest WOE, one encoded column per class and original feature.
3. Continuous target: regularized target mean.
4. No target, constant target, or a target too sparse for safe cross-fitting: robust numeric scaling and categorical log frequency.

The clustering layer still operates on one logical object per original feature. When an original variable generates several encoded columns, the layer reduces that local block to its first standardized component for clustering. Once an original feature is selected, all of its encoded columns are passed to the downstream estimator.

## Binary WOE

For bin `b`, event class `1`, non-event class `0`, smoothing `alpha`, and `B` bins:

```text
WOE_b = log(
    ((n_1b + alpha) / (n_1 + alpha B)) /
    ((n_0b + alpha) / (n_0 + alpha B))
)
```

The value is clipped to a configurable finite range. A bin absent from a training fold carries no evidence and receives zero WOE. Unseen categories and newly appearing missing values also receive neutral WOE unless an explicit training bin exists.

## Leakage-resistant sufficient statistics

A naive five-fold encoder refits every feature five times. `varclus-ace` instead builds:

```text
counts[fold, bin, class]
```

For validation fold `f`:

```text
training_counts[f] = global_counts - counts[f]
```

This produces exact fold-excluded counts without repeating bin discovery or scanning the other folds. The complexity is approximately linear in rows and features after bin assignment.

Numeric bin boundaries are target-independent quantiles. This avoids target leakage through the split points. The number of bins and smoothing strength are selected using out-of-fold predictive loss with a small complexity penalty.

## Selection quality versus descriptive IV

Information value is retained as a descriptive credit-risk diagnostic, but it is not used as the predictive ranking signal. Full-sample IV can be very large for identifiers or rare categories even when they have no out-of-sample value.

The selector therefore ranks supervised representations by fold-excluded predictive gain relative to a fold-excluded prior-only baseline. A random near-unique identifier receives zero predictive gain even if its in-sample IV is large. The same principle is applied to multiclass cross-entropy and regression mean-squared error.

## Missing values

- Numerical supervised mode: missing is a separate bin when observed in training.
- Categorical supervised mode: missing is a separate category.
- Numerical target-free mode: median imputation in robust-scaled space plus an optional missing indicator.
- Missing first appearing in production: neutral/prior encoding.
- Infinite numerical values are treated as missing because they cannot produce stable quantiles.

Missingness can itself be predictive. It is therefore never silently replaced by the global mean in supervised mode.

## High-cardinality categoricals

The default procedure is:

1. normalize levels to strings;
2. retain missing as a distinct token;
3. group levels below the minimum count/frequency into a rare bucket;
4. retain only the most frequent explicit levels above `max_categories`;
5. estimate regularized fold-excluded WOE or target means.

This is O(n) after factorization and does not create a wide one-hot matrix.

## Degenerate and very sparse targets

Cross-fitted target encoding is not statistically defined when the target has no variation or a class occurs fewer than twice. The default behavior is to emit a warning and fall back to target-free preprocessing rather than fail or leak the target. The fitted encoder records `requested_mode_`, `mode_`, and `fallback_reason_`.

## When to return original variables

For linear models, scorecards, neural networks, and generic scikit-learn estimators, use `output="encoded"`.

For models that natively learn categorical splits or ordered target statistics, use `output="original"`. The encoded representation is still used to identify redundant variables, but raw selected columns are passed downstream. This prevents the preselector from unnecessarily constraining a more capable categorical learner.

## Alternatives considered

### Exact optimal binning

Mixed-integer or constraint-programming formulations can optimize information value subject to monotonicity and bin-size restrictions. They are valuable for regulated scorecards and final model documentation, but are too expensive as the universal default across thousands of variables.

Planned option:

```python
VarClusACE(binning="optimal", optimization="thorough")
```

It will be restricted to shortlisted variables or small datasets.

### Factor analysis of mixed data

FAMD/PCAMIX provides a target-free geometric treatment of numerical and categorical variables. It is attractive when no target exists, but changes the original variable-clustering objective and usually expands categoricals into indicator blocks. It remains a candidate for a future `association="famd"` backend.

### Pairwise mixed association matrices

Pearson/Spearman, correlation ratio, Cramér's V, and mutual information can be combined into a mixed association matrix. The resulting matrix is not guaranteed to be positive semidefinite, so it cannot safely replace a correlation matrix in an eigenvalue-driven algorithm without projection or a different clustering objective.

### Native categorical downstream models

For these models, returning original selected columns is normally preferable to forcing WOE. The selection representation and model representation need not be identical.
