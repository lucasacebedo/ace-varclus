import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from varclus_ace import MixedDataEncoder


def _binary_frame(n=600, seed=7):
    rng = np.random.default_rng(seed)
    age = rng.normal(45, 12, size=n)
    income = 30_000 + age * 800 + rng.normal(0, 8_000, size=n)
    segment = np.where(age < 40, "young", np.where(age < 55, "mid", "senior")).astype(object)
    channel = rng.choice(["web", "branch", "partner"], size=n).astype(object)
    age[rng.random(n) < 0.08] = np.nan
    segment[rng.random(n) < 0.07] = None
    logits = -2.0 + 0.04 * (np.nan_to_num(age, nan=45) - 45) + (channel == "partner") * 0.8
    p = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < p).astype(int)
    X = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "segment": segment,
            "channel": channel,
            "region_code": rng.integers(0, 5, size=n),
        }
    )
    return X, y


def test_binary_mixed_data_is_finite_and_grouped():
    X, y = _binary_frame()
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1, random_state=1)
    transformed = encoder.fit_transform(X, y)

    assert transformed.shape == (len(X), X.shape[1])
    assert np.isfinite(transformed).all()
    assert encoder.mode_ == "woe"
    assert len(encoder.feature_groups_) == transformed.shape[1]
    diagnostics = encoder.feature_diagnostics()
    assert set(diagnostics["kind"]) == {"numerical", "categorical"}
    assert diagnostics.loc[diagnostics.feature == "age", "missing_bin"].item()
    assert "oof_predictive_gain" in diagnostics.columns


def test_unseen_categories_and_new_missing_values_are_neutral_and_finite():
    X, y = _binary_frame()
    X["income"] = X["income"].fillna(X["income"].median())
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)
    encoder.fit(X, y)

    test = X.head(3).copy()
    test.loc[test.index[0], "income"] = np.nan
    test.loc[test.index[1], "channel"] = "never-seen"
    transformed = encoder.transform(test)

    assert transformed.shape[0] == 3
    assert np.isfinite(transformed).all()
    income_idx = list(encoder.get_feature_names_out()).index("income__woe")
    channel_idx = list(encoder.get_feature_names_out()).index("channel__woe")
    assert transformed[0, income_idx] == pytest.approx(0.0)
    assert transformed[1, channel_idx] == pytest.approx(0.0)


def test_high_cardinality_identifier_does_not_get_in_sample_perfect_encoding():
    rng = np.random.default_rng(4)
    n = 500
    X = pd.DataFrame({"id": [f"id-{i}" for i in range(n)]})
    y = rng.integers(0, 2, size=n)
    encoder = MixedDataEncoder(
        max_categories=600,
        rare_category_fraction=0.0,
        min_category_count=1,
        optimization="fast",
        n_jobs=1,
        random_state=9,
    )
    transformed = encoder.fit_transform(X, y)
    diagnostics = encoder.feature_diagnostics().iloc[0]

    assert np.allclose(transformed[:, 0], 0.0)
    assert diagnostics["quality"] == pytest.approx(0.0)
    assert diagnostics["oof_predictive_gain"] == pytest.approx(0.0)
    assert diagnostics["information_value"] > 0.0


def test_degenerate_target_falls_back_to_target_free_preprocessing():
    X, _ = _binary_frame(n=80)
    y = np.zeros(len(X), dtype=int)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)

    with pytest.warns(RuntimeWarning, match="falling back to target-free"):
        transformed = encoder.fit_transform(X, y)

    assert encoder.mode_ == "unsupervised"
    assert encoder.requested_mode_ == "woe"
    assert "one observed class" in encoder.fallback_reason_
    assert np.isfinite(transformed).all()


def test_rare_event_that_cannot_be_cross_fitted_falls_back_safely():
    X, _ = _binary_frame(n=80)
    y = np.zeros(len(X), dtype=int)
    y[0] = 1
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)

    with pytest.warns(RuntimeWarning, match="falling back to target-free"):
        transformed = encoder.fit_transform(X, y)

    assert encoder.mode_ == "unsupervised"
    assert "fewer than two observations" in encoder.fallback_reason_
    assert np.isfinite(transformed).all()


def test_multiclass_expands_each_feature_and_tracks_groups():
    rng = np.random.default_rng(5)
    n = 450
    X = pd.DataFrame(
        {
            "amount": rng.lognormal(3, 0.7, size=n),
            "merchant": rng.choice(["a", "b", "c", None], size=n),
        }
    )
    y = rng.integers(0, 3, size=n)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)
    transformed = encoder.fit_transform(X, y)

    assert transformed.shape == (n, X.shape[1] * 3)
    assert np.isfinite(transformed).all()
    assert np.array_equal(np.bincount(encoder.feature_groups_), np.array([3, 3]))


def test_regression_uses_cross_fitted_target_means():
    rng = np.random.default_rng(10)
    n = 400
    category = rng.choice(["low", "mid", "high", None], size=n)
    x = rng.normal(size=n)
    y = x + (category == "high") * 2.0 + rng.normal(scale=0.3, size=n)
    X = pd.DataFrame({"x": x, "category": category})

    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)
    transformed = encoder.fit_transform(X, y)

    assert encoder.mode_ == "target_mean"
    assert transformed.shape == X.shape
    assert np.isfinite(transformed).all()


def test_unsupervised_mode_handles_mixed_data_and_missing_values():
    X, _ = _binary_frame()
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)
    transformed = encoder.fit_transform(X)

    assert encoder.mode_ == "unsupervised"
    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] >= X.shape[1]
    assert np.isfinite(transformed).all()


def test_cloneability():
    estimator = MixedDataEncoder(max_bins=8, smoothing=2.0, cv=3)
    cloned = clone(estimator)
    assert cloned.get_params() == estimator.get_params()


def test_all_missing_constant_and_datetime_columns_do_not_fail():
    n = 120
    X = pd.DataFrame(
        {
            "all_missing_num": [np.nan] * n,
            "constant": [3.0] * n,
            "all_missing_cat": [None] * n,
            "date": pd.date_range("2025-01-01", periods=n, freq="D"),
        }
    )
    y = np.tile([0, 1], n // 2)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)
    transformed = encoder.fit_transform(X, y)
    assert transformed.shape == (n, X.shape[1])
    assert np.isfinite(transformed).all()
    assert "datetime" in set(encoder.feature_diagnostics()["kind"])
