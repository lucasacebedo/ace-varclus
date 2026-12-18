"""scikit-learn 1.10 compatibility and categorical pass-through tests."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from varclus_ace import VarClusACE


@pytest.fixture
def mixed_data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "balance": rng.normal(size=120),
        "utilization": rng.uniform(size=120),
        "segment": pd.Categorical(rng.choice(["retail", "sme", "corporate"], 120)),
    })
    y = ((X["utilization"] > 0.6) | (X["balance"] > 1)).astype(int)
    return X, y


def test_clone_and_get_params():
    estimator = VarClusACE(output="original")
    cloned = clone(estimator)
    assert cloned.get_params(deep=True) == estimator.get_params(deep=True)


def test_original_output_preserves_categorical_dtype(mixed_data):
    X, y = mixed_data
    selector = VarClusACE(output="original")
    result = selector.fit_transform(X, y)
    assert isinstance(result, pd.DataFrame)
    if "segment" in result.columns:
        assert isinstance(result["segment"].dtype, pd.CategoricalDtype)


def test_native_categorical_downstream_pipeline(mixed_data):
    X, y = mixed_data
    pipe = make_pipeline(
        VarClusACE(output="original"),
        HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42),
    )
    scores = cross_val_score(pipe, X, y, cv=3, scoring="roc_auc")
    assert len(scores) == 3
    assert np.isfinite(scores).all()


def test_default_encoded_pipeline(mixed_data):
    X, y = mixed_data
    pipe = make_pipeline(VarClusACE(), HistGradientBoostingClassifier(random_state=42))
    pipe.fit(X, y)
    assert pipe.predict(X).shape == (len(X),)
