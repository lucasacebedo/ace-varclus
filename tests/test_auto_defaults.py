import numpy as np
import pandas as pd
import pytest

from varclus_ace import VarClusACE


def _screening_frame(n: int = 800, seed: int = 23):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "signal": latent + rng.normal(scale=0.15, size=n),
            "signal_copy": latent + rng.normal(scale=0.18, size=n),
            "segment": np.where(latent > 0, "positive", "negative"),
            "noise": rng.normal(size=n),
            "customer_id": [f"customer-{value}" for value in range(n)],
            "constant": 1.0,
            "all_missing": np.nan,
        }
    )
    y = (latent + rng.normal(scale=0.55, size=n) > 0).astype(int)
    return X, y


def test_default_screening_removes_degenerate_and_identifier_like_features():
    X, y = _screening_frame()
    selector = VarClusACE(optimization="fast", n_jobs=1, random_state=23)
    transformed = selector.fit_transform(X, y)

    status = dict(zip(selector.feature_names_in_, selector.feature_status_))
    assert status["all_missing"] == "all_missing"
    assert status["constant"] == "constant"
    assert status["customer_id"] == "identifier_like"
    assert "all_missing" not in selector.selected_features_
    assert "constant" not in selector.selected_features_
    assert "customer_id" not in selector.selected_features_
    assert {"signal", "signal_copy", "segment"} & set(selector.selected_features_)
    assert np.isfinite(transformed).all()
    assert selector.quality_ == "balanced"
    assert selector.diagnostics_["n_screened_features"] == 3


def test_default_fallback_keeps_all_degenerate_input_executable():
    n = 120
    X = pd.DataFrame(
        {
            "constant": np.ones(n),
            "all_missing": [np.nan] * n,
        }
    )
    y = np.tile([0, 1], n // 2)

    selector = VarClusACE(optimization="fast", n_jobs=1)
    transformed = selector.fit_transform(X, y)

    assert transformed.shape[0] == n
    assert transformed.shape[1] >= 1
    assert np.isfinite(transformed).all()
    assert "fallback" in set(selector.feature_status_)
    assert len(selector.selected_features_) == 1


def test_auto_representatives_keep_second_axis_when_cluster_is_not_one_dimensional():
    rng = np.random.default_rng(31)
    n = 900
    first = rng.normal(size=n)
    second = 0.1 * first + np.sqrt(1.0 - 0.1**2) * rng.normal(size=n)
    X = pd.DataFrame({"first": first, "second": second})

    selector = VarClusACE(optimization="fast", n_jobs=1, random_state=31)
    transformed = selector.fit_transform(X)

    assert len(selector.cluster_model_.clusters) == 1
    assert selector.representatives_per_cluster_[0] == 2
    assert len(selector.selected_features_) == 2
    assert transformed.shape[1] == 2


def test_degenerate_target_uses_target_free_defaults_and_zero_predictive_weight():
    rng = np.random.default_rng(41)
    X = pd.DataFrame(
        {
            "x": rng.normal(size=200),
            "category": rng.choice(["a", "b", "c"], size=200),
        }
    )
    y = np.ones(200, dtype=int)

    selector = VarClusACE(optimization="fast", n_jobs=1)
    with pytest.warns(RuntimeWarning, match="falling back"):
        selector.fit(X, y)

    assert selector.preprocessor_.mode_ == "unsupervised"
    assert selector.supervised_weight_ == 0.0
    assert selector.signal_strength_ == 0.0


def test_screening_none_disables_default_prefilter():
    X, y = _screening_frame(n=300)
    selector = VarClusACE(
        screening="none",
        optimization="fast",
        quality="fast",
        n_jobs=1,
    )
    selector.fit(X, y)

    assert set(selector.feature_status_) == {"active"}
    assert len(selector.active_feature_indices_) == X.shape[1]


def test_quality_auto_uses_fast_mode_for_wide_feature_sets():
    selector = VarClusACE()
    assert selector._resolve_quality(256) == "balanced"
    assert selector._resolve_quality(257) == "fast"
