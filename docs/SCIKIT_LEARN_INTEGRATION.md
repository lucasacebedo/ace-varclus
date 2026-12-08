# scikit-learn integration

## Estimator contracts

Both public classes inherit from `BaseEstimator` and `TransformerMixin`. Constructor arguments are assigned directly to attributes, allowing:

- `clone`;
- nested parameter access;
- `Pipeline` integration;
- cross-validation;
- grid/randomized search;
- feature-name retrieval;
- support-mask inspection.

## Preferred pipeline pattern

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from varclus_ace import VarClusACE

pipeline = make_pipeline(
    VarClusACE(),
    LogisticRegression(max_iter=1000),
)
pipeline.fit(X_train, y_train)
```

The pipeline calls `fit_transform` on the training data, preserving internal cross-fitting. Validation/test data later use `transform`.

## Why pre-fitting before cross-validation is leakage

This pattern is unsafe:

```python
selector = VarClusACE()
X_selected = selector.fit_transform(X, y)
score = cross_val_score(model, X_selected, y, cv=5)
```

The selector has already seen all target values when creating the representation and selecting variables. Even though its internal encoding is cross-fitted, the final feature selection and full dataset preprocessing decisions were made before the external folds.

Use:

```python
pipeline = make_pipeline(VarClusACE(), model)
score = cross_val_score(pipeline, X, y, cv=5)
```

Now each outer training fold independently fits the complete selector.

## Nested hyperparameter search

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline(
    [
        ("select", VarClusACE()),
        ("model", LogisticRegression(max_iter=1000)),
    ]
)

search = GridSearchCV(
    pipeline,
    {
        "select__max_second_eigenvalue": [0.8, 1.0, 1.2],
        "select__supervised_weight": ["auto", 0.25, 0.50],
        "model__C": [0.1, 1.0, 10.0],
    },
    scoring="roc_auc",
    cv=5,
    n_jobs=-1,
)
search.fit(X, y)
```

When outer search already uses `n_jobs=-1`, set `select__n_jobs=1` explicitly to avoid nested CPU oversubscription. Large standalone fits may leave `n_jobs=None` to use adaptive all-core parallelism.

## Parameters worth tuning explicitly

The default path is intended to be strong, but the following may be searched under nested validation:

- `max_second_eigenvalue` controls cluster granularity;
- `representatives_per_cluster` controls compression aggressiveness;
- `supervised_weight` controls predictive versus structural ranking;
- `screening` supports parity/audit comparisons;
- `quality` trades speed for local-search depth;
- `output` depends on downstream estimator capability.

Avoid tuning bin/smoothing grids independently unless there is enough data for nested validation. Their defaults already use internal OOF loss.

## Output modes

### Encoded

```python
VarClusACE(output="encoded")
```

Best for:

- linear/logistic regression;
- scorecards;
- neural networks expecting numeric matrices;
- generic estimators without categorical support;
- pipelines where all later stages require finite numeric input.

### Original

```python
VarClusACE(output="original")
```

Best for:

- models with native categorical handling;
- models with native missing-value splits;
- workflows where the selector should choose columns but not determine final representation.

The encoded representation is still used internally to cluster and rank variables.

## Classification example

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from varclus_ace import VarClusACE

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model = make_pipeline(
    VarClusACE(positive_label=1),
    HistGradientBoostingClassifier(random_state=42),
)

result = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring={"auc": "roc_auc", "logloss": "neg_log_loss"},
    return_estimator=True,
)
```

Each fitted fold estimator exposes its own selected features:

```python
fold_features = [
    fitted.named_steps["varclusace"].selected_features_.tolist()
    for fitted in result["estimator"]
]
```

This can be used to measure selection stability.

## Regression example

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline

model = make_pipeline(
    VarClusACE(),
    HistGradientBoostingRegressor(random_state=42),
)

result = cross_validate(
    model,
    X,
    y,
    cv=KFold(5, shuffle=True, random_state=42),
    scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
)
```

## Multiclass example

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

model = make_pipeline(
    VarClusACE(),
    LogisticRegression(max_iter=2000),
)
model.fit(X_train, y_train)
```

A selected original feature contributes all class-specific WOE columns to the estimator.

## ColumnTransformer interaction

`VarClusACE` is designed to replace many mixed-data preprocessing steps, so it normally sits before the estimator without a `ColumnTransformer`.

A `ColumnTransformer` remains useful when:

- text/image columns require specialized transformations;
- some features must bypass selection;
- separate domain transformations are required before variable clustering.

If a `ColumnTransformer` emits an anonymous NumPy array, feature names may become synthetic. Prefer pandas output or explicit names when auditability matters.

## Feature-name behavior

- DataFrame fit preserves original names.
- Array fit generates `x0`, `x1`, ... names.
- `get_feature_names_out()` returns selected encoded names or original names according to `output`.
- transform-time DataFrames must contain all fitted columns.

## Serialization

Standard `pickle`/`joblib` serialization should work within compatible Python/package environments because fitted state is composed of Python objects, NumPy arrays, and pandas-compatible metadata.

However, alpha releases do not guarantee cross-version serialized compatibility. For production, persist:

- package version;
- Python version;
- NumPy/pandas/scikit-learn versions;
- source commit;
- constructor parameters;
- a small transform regression fixture.

## Metadata routing and sample weights

The current estimators do not implement sample weights or advanced metadata routing. Passing such metadata through a pipeline does not make it available to internal encoders. This is a roadmap item.

## Time-series and grouped validation

Internal folds are shuffled KFold/StratifiedKFold. For temporal or grouped data, the outer pipeline protects evaluation leakage, but the selector's internal target encoding can still mix future/past or groups within an outer training fold.

Until group/time-aware internal cross-fitting is implemented, use one of these approaches:

- target-free mode for the selector;
- precomputed leakage-safe encodings outside the selector under a carefully designed pipeline;
- explicitly accept the limitation only when time/group dependence is immaterial.
