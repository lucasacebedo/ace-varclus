# Getting started

## Installation

The repository ships as a Python package with a PyO3 Rust native extension and requires Python 3.12 or later.

```bash
git clone https://github.com/lucasacebedo/ace-varclus.git
cd ace-varclus
python -m pip install -U pip
python -m pip install -e .
```

For development and tests:

```bash
python -m pip install -e ".[dev]"
pytest -q
```

For the documentation site:

```bash
python -m pip install -e ".[docs]"
mkdocs serve
```

## Minimal feature selection

```python
from varclus_ace import VarClusACE

selector = VarClusACE()
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)

print(selector.selected_features_)
print(selector.diagnostics_)
```

The default output is a dense numerical NumPy array containing the encoded columns associated with the selected original variables.

## Use inside a pipeline

`VarClusACE` should normally remain inside the model pipeline. This ensures that every external cross-validation split refits preprocessing, target encoding, screening, clustering, and selection using only the training fold.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from varclus_ace import VarClusACE

model = make_pipeline(
    VarClusACE(),
    HistGradientBoostingClassifier(random_state=42),
)
model.fit(X_train, y_train)
probability = model.predict_proba(X_test)[:, 1]
```

## Binary credit-risk target

The default positive class is the largest sorted target label. Declare the event explicitly when that convention is not appropriate.

```python
selector = VarClusACE(positive_label="bad")
```

For a conventional `0/1` bad-event target:

```python
selector = VarClusACE(positive_label=1)
```

The default binary representation is regularized, cross-fitted weight of evidence.

## Regression

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from varclus_ace import VarClusACE

model = make_pipeline(
    VarClusACE(),
    HistGradientBoostingRegressor(random_state=42),
)
model.fit(X_train, y_train)
```

Continuous targets use cross-fitted regularized target means. A `(n, 1)` target is normalized to one dimension; continuous multioutput targets currently use the first output and emit a `RuntimeWarning`.

## Multiclass classification

```python
selector = VarClusACE()
X_encoded = selector.fit_transform(X_train, y_multiclass)
```

Each original feature produces one one-vs-rest WOE column per target class. These columns remain grouped as one logical original variable for clustering and support masks.

## Target-free use

`y` is optional.

```python
selector = VarClusACE()
X_selected = selector.fit_transform(X)
```

Without a usable target:

- numerical and datetime variables use robust median/IQR scaling;
- a missing indicator is added when missing values are observed and `add_missing_indicators="auto"`;
- categorical variables use smoothed log-frequency encoding;
- predictive weight is exactly zero, so selection is purely structural.

## Return original columns for native categorical models

For downstream estimators that process categories and missing values natively, use the encoded representation only for selection and return the selected raw columns.

```python
selector = VarClusACE(output="original")
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)
```

When `X` is a pandas DataFrame, the returned object is a DataFrame preserving original values and dtypes as far as pandas slicing permits.

## Parallel preprocessing

Independent variables are processed through Joblib threads.

```python
selector = VarClusACE(n_jobs=-1)
```

For nested parallel searches, set `n_jobs=1` on `VarClusACE` explicitly if the outer `GridSearchCV`, `RandomizedSearchCV`, or cross-validation layer already uses all cores. `n_jobs=None` now enables adaptive full-machine parallelism on large fits.

## Inspect the fitted result

```python
selector.selected_features_
selector.selected_encoded_features_
selector.active_features_
selector.dropped_features_
selector.get_support()
selector.get_support(indices=True)
selector.get_feature_names_out()
selector.cluster_summary()
selector.feature_diagnostics()
selector.best_params_
selector.diagnostics_
```

See [Diagnostics](DIAGNOSTICS.md) for the exact meaning of every field.
