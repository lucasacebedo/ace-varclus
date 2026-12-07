# Automatic defaults — 0.3 alpha

## Objective

The default constructor must be the preferred production path:

```python
selector = VarClusACE()
```

A user should not have to decide how to encode mixed data, handle missing values, identify unusable variables, choose clustering effort, balance structural and predictive evidence, or decide whether a cluster needs one or two representatives.

The automatic policy is conservative. It removes only variables that are unusable or strongly resemble identifiers without validated predictive evidence. It does not apply a broad univariate feature-selection threshold to ordinary variables because that could remove interaction effects.

## Processing sequence

1. Infer numerical, categorical, boolean, and datetime types.
2. Build leakage-resistant supervised encodings when a valid target exists.
3. Build a target-free robust representation otherwise.
4. Collapse multi-output encodings to one clustering representation per original feature.
5. Profile each original input.
6. Screen clearly unusable features.
7. Resolve clustering effort from the number of active variables.
8. Build the variable hierarchy.
9. Blend structural separation with out-of-fold predictive quality.
10. Retain one or two representatives from each cluster.
11. Return encoded or original selected columns.

## Conservative screening

`screening="auto"` removes a feature before the correlation matrix is constructed when one of the following conditions holds.

### All missing

No observed value exists in the training data.

### Constant

The input has at most one observed value or its clustering representation has effectively zero variance.

### Identifier-like

A supervised categorical feature is classified as identifier-like only when all of the following are true:

- at least 50 observed categories;
- at least 95% of observed rows have distinct categories;
- fold-excluded predictive gain is at most 0.1%.

The predictive requirement is essential. A high-cardinality variable with genuine out-of-fold signal is not removed merely because it has many levels.

If every feature is screened, one non-empty feature is marked `fallback` and retained. This guarantees a non-empty transformer output.

To disable screening:

```python
VarClusACE(screening="none")
```

## Adaptive clustering effort

`quality="auto"` resolves to:

- `balanced` for up to 256 active variables;
- `fast` above 256 active variables.

This threshold is based on active variables after screening, because eigensolver and local-search cost depend on the correlation-matrix width rather than the original raw width.

`exact` remains an explicit validation mode.

## Adaptive predictive weighting

Structural quality is:

```text
1 / (1 + RS_Ratio)
```

Predictive quality is the fold-excluded improvement relative to a prior-only baseline. The selector estimates signal reliability from the upper quartile of positive predictive gains.

When no safe supervised encoding exists, predictive weight is zero. Otherwise the automatic weight ranges from 0.35 to 0.65 as validated signal becomes stronger.

This prevents tiny random differences in out-of-fold loss from dominating a stable structural representative while allowing clear predictive evidence to choose the better member of a correlated group.

## Adaptive representatives

A cluster normally contributes one variable.

The default keeps two variables when:

- the cluster contains at least two variables; and
- its second eigenvalue is at least 0.75.

It also keeps two from large clusters whose first component explains less than 60% of the cluster variance.

This avoids discarding a meaningful second axis from a cluster that is below the split threshold but is still materially multidimensional. An explicit integer in `representatives_per_cluster` overrides this policy.

## Diagnostics

The fitted selector exposes:

```python
selector.feature_status_
selector.active_features_
selector.dropped_features_
selector.screening_summary_
selector.quality_
selector.signal_strength_
selector.supervised_weight_
selector.representatives_per_cluster_
```

`feature_diagnostics()` combines:

- input type and dtype;
- unique count and unique ratio;
- missing rate;
- encoding mode and smoothing;
- out-of-fold loss and gain;
- information value or mutual information where applicable;
- cluster membership;
- own-cluster and nearest-cluster R²;
- structural, predictive, and final selection scores;
- screening and selected status.

## Design boundary

The automatic screen deliberately does not remove every variable with weak univariate target association. Such a rule could discard variables that are useful only through interactions, nonlinear splits, or conditional effects.

Broader predictive pruning should be a separate, explicitly validated stage using the final model family and nested cross-validation.
