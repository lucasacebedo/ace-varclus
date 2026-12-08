# Automatic defaults

The design principle of `0.4.0a5` is that the no-argument constructor should be the preferred path:

```python
selector = VarClusACE()
```

Automatic behavior is conservative. It removes only clearly unusable variables or categorical identifiers without validated out-of-fold signal. It does not perform broad univariate pruning because weak marginal variables can still matter through interactions or nonlinear downstream models.

## Complete default policy

| Decision | Default resolution |
|---|---|
| Target encoding | Binary WOE, multiclass one-vs-rest WOE, regression target mean, or target-free robust/frequency encoding. |
| Cross-fitting folds | Up to five, reduced to the smallest class count or sample count. |
| Optimization budget | `thorough`, `balanced`, or `fast` from $n\times p$. |
| Numeric bin candidates | Adaptive quantile-bin candidate set. |
| Smoothing | Selected by out-of-fold target-specific loss. |
| Missing values | Explicit supervised bin/level or robust target-free treatment. |
| Rare categories | Absolute/relative pooling with a 256-category default cap. |
| Screening | All-missing, constant, and categorical identifier-like variables. |
| Clustering quality | `fast` for 25k+ rows or >128 active variables; otherwise `balanced`. |
| Split threshold | Second eigenvalue threshold of 1.0. `component` stays `principal`, `matrix` stays `correlation`, and `proportion` stays unset. |
| Predictive weight | Zero without safe supervision; otherwise 0.35 to 0.65 from signal strength. |
| Representatives | One, or two for materially multidimensional clusters. |
| Output | Selected encoded columns. |
| Random seed | 42. |
| Parallelism | `n_jobs=None` auto-resolves to all CPU workers for large fits and one worker for small fits. |

## Optimization budget

Let

```text
work = n_rows * n_original_features
```

The default resolves to:

```text
n_rows >= 50,000 or work >= 2,000,000 -> fast
work >= 250,000                        -> balanced
otherwise                              -> thorough
```

The large-data rule deliberately prefers a single robust candidate configuration for interactive experimentation.

### Consequences

`fast` evaluates one heuristic bin count and smoothing 2.0. `balanced` evaluates a compact candidate grid. `thorough` evaluates the widest current alpha grid.

## Automatic integer typing

An integer is treated as categorical only when:

- its unique count is no greater than `min(32, max(8, floor(sqrt(n))))`; and
- its unique ratio is no greater than 2%.

Override with:

```python
VarClusACE(integer_as_categorical=True)
VarClusACE(integer_as_categorical=False)
VarClusACE(categorical_features=["region_code"])
VarClusACE(numerical_features=["ordinal_score"])
```

## Automatic missing indicators

In target-free numeric mode, a missing indicator is added when missing values are observed. In supervised mode, missing is represented as an explicit bin when seen during fit, so a separate indicator is not added.

## Screening

### `all_missing`

No observed input value.

### `constant`

At most one observed value or clustering-representation variance at or below $10^{-12}$.

### `identifier_like`

Only in supervised mode and only for categorical variables:

- at least 50 observed categories;
- at least 95% unique among observed rows;
- out-of-fold predictive gain at or below 0.001.

A high-cardinality variable with genuine out-of-fold signal remains active.

### `fallback`

If screening would leave no active variables, one feature is retained. The highest-quality non-all-missing variable is preferred; if every column is all missing, the first original feature is retained.

Disable all selector screening with:

```python
VarClusACE(screening="none")
```

Preprocessing still handles missing, rare levels, and unknown values.

## Automatic clustering effort

After screening:

```text
rows >= 25,000 or active features > 128 -> fast
otherwise                                -> balanced
```

Use `quality="exact"` only for small reference studies. An explicit `quality` overrides the automatic rule.

## Automatic predictive weight

Let $q_j$ be leakage-resistant out-of-fold predictive gain. Positive gains are summarized by their 75th percentile $q_{0.75}$.

```text
signal_strength = clip(q75 / 0.05, 0, 1)
```

When a safe supervised target exists:

```text
supervised_weight = 0.35 + 0.30 * signal_strength
```

Thus the weight lies between 0.35 and 0.65. Without safe supervised evidence it is exactly zero.

The final score is:

```text
selection_score = (1 - weight) * structural_score
                  + weight * predictive_score
```

where `structural_score = 1 / (1 + rs_ratio)` and `predictive_score` is percentile rank multiplied by signal strength.

## Automatic representatives

One representative is retained unless:

```text
eigenvalue_2 >= 0.75
```

or

```text
cluster size >= 5 and eigenvalue_1 / cluster size < 0.60
```

Then two are retained. The rule is capped by actual cluster size.

## Default event class

For a binary target, the largest sorted label is the event. This is a convenience convention, not a credit-risk semantic rule.

Use:

```python
VarClusACE(positive_label="bad")
```

when the event label is not the largest sorted value.

## Default unknown values

- binary WOE: neutral WOE zero unless mapped to an existing rare bucket;
- binary target rate: global smoothed prior;
- regression: global target mean;
- multiclass WOE: zero vector;
- target-free categorical: rare log-frequency when a rare bucket exists, otherwise add-one unknown frequency;
- target-free numeric: fitted median/scale and optional missing indicator.

## Automatic parallelism

`n_jobs=None` is adaptive. Large standalone fits resolve internally to all available workers; small fits remain single-threaded to avoid scheduling overhead. When `VarClusACE` is nested inside an outer parallel cross-validation or hyperparameter search, set `n_jobs=1` explicitly if you want to prevent nested parallelism.

```python
VarClusACE(n_jobs=1)   # explicit single-worker inner fit
VarClusACE(n_jobs=-1)  # explicit all-worker fit
```

## Inspect resolved defaults

```python
selector.preprocessor_.optimization_
selector.quality_
selector.signal_strength_
selector.supervised_weight_
selector.representatives_per_cluster_
selector.feature_status_
selector.best_params_
selector.diagnostics_
```
