# Hypothetical 150-variable result

This example illustrates the shape of a fitted result. It is not a measured benchmark and does not claim a specific predictive uplift or runtime.

## Scenario

Assume a binary credit-risk development sample with:

- 500,000 rows;
- 150 original variables;
- 95 numerical variables;
- 45 categorical variables;
- 10 datetime/boolean/ordinal variables;
- target `bad = 1`;
- mixed missing rates from 0% to 35%;
- correlated families for affordability, delinquency, utilization, bureau history, application behavior, and transaction activity.

The pipeline is:

```python
from varclus_ace import VarClusACE

selector = VarClusACE(
    positive_label=1,
    n_jobs=-1,
    random_state=42,
)
X_selected = selector.fit_transform(X_train, y_train)
```

## Illustrative funnel

```mermaid
flowchart LR
    A[150 original variables] --> B[16 screened]
    A --> C[134 active variables]
    C --> D[28 clusters]
    D --> E[42 selected original variables]
    E --> F[42 encoded columns for binary WOE]
```

Illustrative screening:

| Status | Variables |
|---|---:|
| Active | 134 |
| Constant | 5 |
| All missing | 3 |
| Identifier-like | 8 |
| Fallback | 0 |
| Total | 150 |

Illustrative selection:

| Metric | Value |
|---|---:|
| Input variables | 150 |
| Active in clustering | 134 |
| Final clusters | 28 |
| Clusters retaining one representative | 14 |
| Clusters retaining two representatives | 14 |
| Selected original variables | 42 |
| Selected fraction | 28.0% |

The arithmetic is:

```math
14\times1+14\times2=42.
```

## Hypothetical `diagnostics_`

```python
{
    "n_input_features": 150,
    "n_active_features": 134,
    "n_screened_features": 16,
    "screening_summary": {
        "active": 134,
        "identifier_like": 8,
        "constant": 5,
        "all_missing": 3,
    },
    "n_encoded_features": 150,
    "n_clusters": 28,
    "n_selected_original_features": 42,
    "n_selected_encoded_features": 42,
    "target_type": "binary",
    "encoding_mode": "woe",
    "quality": "balanced",
    "output": "encoded",
}
```

Because this is binary WOE, each selected original feature contributes one encoded column. In multiclass classification, selected encoded width would generally exceed 42.

## Hypothetical resolved policy

```python
{
    "encoding": "woe",
    "optimization": "fast",
    "quality": "balanced",
    "screening": "auto",
    "max_second_eigenvalue": 1.0,
    "supervised_weight": 0.58,
    "signal_strength": 0.77,
    "representatives_per_cluster": {
        0: 2,
        1: 1,
        2: 2,
        3: 1,
        # ...
        27: 2,
    },
}
```

`optimization` resolves to `fast` because $500{,}000\times150=75{,}000{,}000>50{,}000{,}000$. `quality` remains `balanced` because only 134 active variables enter clustering, below the 256-variable threshold.

## Hypothetical cluster extract

| Cluster | Size | $\lambda_1$ | $\lambda_2$ | Variance proportion | Selected | Example theme |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 12 | 9.84 | 0.92 | 0.820 | 2 | utilization and balances |
| 1 | 8 | 6.91 | 0.44 | 0.864 | 1 | application affordability |
| 2 | 7 | 5.42 | 0.81 | 0.774 | 2 | recent delinquency |
| 3 | 5 | 2.71 | 0.71 | 0.542 | 2 | digital behavior |
| 4 | 4 | 3.53 | 0.29 | 0.883 | 1 | bureau age/history |
| 5 | 3 | 2.19 | 0.55 | 0.730 | 1 | channel and acquisition |

Cluster 0 keeps two because $\lambda_2\ge0.75$. Cluster 3 keeps two because its size is at least five and first-component variance proportion is below 0.60.

## Hypothetical feature extract

| Feature | Cluster | OOF gain | $R^2_{own}$ | $R^2_{nearest}$ | RS ratio | Structural score | Predictive score | Final score | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| revolving_utilization_3m | 0 | 0.061 | 0.94 | 0.42 | 0.103 | 0.907 | 0.770 | 0.828 | yes |
| revolving_utilization_6m | 0 | 0.054 | 0.92 | 0.46 | 0.148 | 0.871 | 0.731 | 0.790 | yes |
| revolving_balance | 0 | 0.028 | 0.89 | 0.48 | 0.212 | 0.825 | 0.592 | 0.690 | no |
| credit_limit | 0 | 0.009 | 0.84 | 0.52 | 0.333 | 0.750 | 0.323 | 0.502 | no |
| application_income | 1 | 0.022 | 0.91 | 0.31 | 0.130 | 0.885 | 0.500 | 0.662 | yes |
| monthly_income_copy | 1 | 0.018 | 0.89 | 0.33 | 0.164 | 0.859 | 0.438 | 0.615 | no |

With illustrative weight $w=0.58$:

```math
F_j=0.42S_j+0.58P_j.
```

For `revolving_utilization_3m`:

```math
F\approx0.42(0.907)+0.58(0.770)=0.828.
```

## Screened-feature extract

| Feature | Status | Missing rate | Unique ratio | OOF gain | Reason |
|---|---|---:|---:|---:|---|
| internal_customer_id | identifier_like | 0.000 | 1.000 | 0.0000 | near-unique categorical ID with no OOF value |
| application_uuid | identifier_like | 0.000 | 1.000 | 0.0002 | near-unique categorical ID with negligible OOF value |
| retired_flag_v1 | constant | 0.000 | 0.001 | 0.0000 | one observed value |
| legacy_score_99 | all_missing | 1.000 | 0.000 | 0.0000 | no observed values |

## Interpreting the result

The 42 selected variables are not necessarily the 42 strongest univariate predictors. They are representatives chosen to jointly satisfy:

- coverage of distinct correlation dimensions;
- low ambiguity across clusters;
- out-of-fold predictive evidence;
- retention of a second axis where one feature would oversimplify the cluster.

## What must still be validated

Before accepting the subset:

1. place the selector inside external cross-validation;
2. compare downstream performance against all variables;
3. measure calibration and business-segment stability;
4. inspect feature-selection frequency across folds;
5. review screened identifiers and policy-sensitive variables;
6. evaluate time/out-of-time performance;
7. retain full audit diagnostics.

The example is a documentation mock result. Real cluster counts, selected width, predictive weight, and performance must be computed from the actual dataset.
