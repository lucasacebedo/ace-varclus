# Mixed-data design summary

This compatibility page summarizes the mixed-data layer. The complete treatment is in [Preprocessing](PREPROCESSING.md), and every formula is in [Mathematical specification](MATHEMATICAL_SPECIFICATION.md).

## Supported inputs

- numerical variables;
- categorical/string variables;
- booleans;
- datetimes;
- missing and non-finite numeric values;
- previously unseen transform-time values.

## Target-dependent representation

| Target | Representation |
|---|---|
| Binary | Cross-fitted regularized WOE by default. |
| Multiclass | Cross-fitted one-vs-rest WOE vector. |
| Continuous | Cross-fitted regularized target mean. |
| No safe target | Robust numeric scaling and smoothed log frequency. |

## Key design decisions

1. Cross-fitting is mandatory for supervised training encodings.
2. Numeric split points are target-independent quantiles.
3. Missing values are modeled explicitly when observed.
4. Rare categories are pooled before target statistics are calculated.
5. Unknown values have stable mode-specific fallbacks.
6. Feature selection operates at original-variable level even when encoding expands columns.
7. Full-data IV/MI are diagnostics, not predictive ranking signals.
8. Selection representation and downstream representation can differ through `output="original"`.

## Recommended use

```python
from sklearn.pipeline import make_pipeline
from varclus_ace import VarClusACE

pipeline = make_pipeline(VarClusACE(), downstream_model)
```

See [scikit-learn integration](SCIKIT_LEARN_INTEGRATION.md) for leakage-safe evaluation.
