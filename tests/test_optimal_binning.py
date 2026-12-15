import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from varclus_ace import MixedDataEncoder, VarClusACE
from varclus_ace._optimal_binning import (
    _fit_binary_optimal_woe_python,
    fit_binary_optimal_woe,
)
from varclus_ace._backend import native_available


def _binary_signal(n=2400, seed=20261212):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    logits = -1.2 + 1.8 * (x > -0.5) + 1.4 * (x > 0.8) + 0.25 * z
    p = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < p).astype(np.int8)
    X = pd.DataFrame({"x": x, "z": z})
    return X, y


def test_optimal_binning_is_default_and_cross_fitted():
    X, y = _binary_signal()
    encoder = MixedDataEncoder(
        optimization="balanced",
        integer_as_categorical=False,
        n_jobs=1,
        random_state=17,
    )
    transformed = encoder.fit_transform(X, y)
    row = encoder.feature_diagnostics().set_index("feature").loc["x"]

    assert encoder.numeric_binning == "optimal"
    assert row["binning_method"] == "optimal_merge_oof"
    assert row["prebins"] >= row["n_bins"]
    assert row["merge_steps"] > 0
    assert row["oof_loss"] < row["oof_baseline_loss"]
    assert np.isfinite(transformed).all()
    if native_available():
        assert row["binning_engine"] == "rust_native_oof"
        assert np.isfinite(row["oof_auc"])
        assert np.isfinite(row["oof_gini"])
        assert 0.5 <= row["oof_auc"] <= 1.0


def test_legacy_quantile_binning_remains_available():
    X, y = _binary_signal()
    encoder = MixedDataEncoder(
        numeric_binning="quantile",
        optimization="balanced",
        integer_as_categorical=False,
        n_jobs=1,
    )
    encoder.fit_transform(X, y)
    diagnostics = encoder.feature_diagnostics()
    assert set(diagnostics["binning_method"]) == {"quantile"}


def test_random_target_does_not_get_large_oof_gain_from_supervised_cuts():
    rng = np.random.default_rng(99)
    n = 4000
    X = pd.DataFrame({"x": rng.normal(size=n)})
    y = rng.integers(0, 2, size=n, dtype=np.int8)
    encoder = MixedDataEncoder(
        optimization="fast",
        integer_as_categorical=False,
        n_jobs=1,
        random_state=99,
    )
    encoder.fit_transform(X, y)
    row = encoder.feature_diagnostics().iloc[0]
    assert row["oof_predictive_gain"] < 0.10


def test_binning_table_reconciles_counts_events_and_woe():
    X, y = _binary_signal(n=1200)
    X.loc[X.index[:40], "x"] = np.nan
    encoder = MixedDataEncoder(
        optimization="balanced",
        integer_as_categorical=False,
        n_jobs=1,
    ).fit(X, y)

    table = encoder.binning_table(X, y, "x")
    assert table["count"].sum() == len(X)
    assert table["events"].sum() == int(y.sum())
    assert "MISSING" in set(table["interval"])
    assert table["binning_method"].eq("optimal_merge_oof").all()
    assert np.isfinite(table["encoded_value"]).all()


def test_varclus_propagates_numeric_binning_configuration():
    X, y = _binary_signal(n=1000)
    selector = VarClusACE(
        numeric_binning="quantile",
        integer_as_categorical=False,
        n_jobs=1,
        output="encoded",
    )
    selector.fit(X, y)
    assert selector.preprocessor_.numeric_binning == "quantile"


def test_weak_numeric_signal_uses_quantile_screening_fast_path():
    rng = np.random.default_rng(20261212)
    n = 5000
    X = pd.DataFrame({"noise": rng.normal(size=n)})
    y = rng.integers(0, 2, size=n, dtype=np.int8)
    encoder = MixedDataEncoder(
        optimization="balanced",
        integer_as_categorical=False,
        optimal_screening_threshold=0.02,
        n_jobs=1,
        random_state=7,
    )
    encoder.fit_transform(X, y)
    row = encoder.feature_diagnostics().iloc[0]
    assert row["binning_method"] == "quantile_screened"
    assert bool(row["optimal_screened"])


def test_optimal_guardrails_are_recorded_and_respected():
    X, y = _binary_signal(n=3000)
    encoder = MixedDataEncoder(
        optimization="balanced",
        integer_as_categorical=False,
        optimal_screening_threshold=0.0,
        optimal_min_bin_fraction=0.01,
        optimal_min_events=3,
        optimal_min_nonevents=3,
        n_jobs=1,
        random_state=11,
    )
    encoder.fit_transform(X, y)
    row = encoder.feature_diagnostics().set_index("feature").loc["x"]
    assert row["binning_method"] == "optimal_merge_oof"
    assert row["min_bin_fraction"] == 0.01
    assert row["min_events"] == 3
    assert row["min_nonevents"] == 3
    assert row["n_bins"] <= 20


def test_varclus_propagates_optimal_fast_path_controls():
    X, y = _binary_signal(n=1200)
    selector = VarClusACE(
        optimal_screening_threshold=0.02,
        optimal_min_bin_fraction=0.015,
        optimal_min_events=4,
        optimal_min_nonevents=6,
        integer_as_categorical=False,
        n_jobs=1,
    )
    selector.fit(X, y)
    pre = selector.preprocessor_
    assert pre.optimal_screening_threshold == 0.02
    assert pre.optimal_min_bin_fraction == 0.015
    assert pre.optimal_min_events == 4
    assert pre.optimal_min_nonevents == 6



def test_native_guardrails_preserve_nonmonotonic_u_shape_signal():
    rng = np.random.default_rng(20261215)
    n = 14000
    x = rng.uniform(-3.0, 3.0, size=n)
    tail = np.abs(x) > 1.15
    probability = np.where(tail, 0.78, 0.12)
    probability += 0.04 * np.cos(x * 2.5)
    probability = np.clip(probability, 0.02, 0.98)
    y = (rng.random(n) < probability).astype(np.int8)
    X = pd.DataFrame({"u": x})

    encoder = MixedDataEncoder(
        optimization="balanced",
        integer_as_categorical=False,
        optimal_screening_threshold=0.0,
        optimal_min_bin_fraction=0.01,
        optimal_min_events=5,
        optimal_min_nonevents=5,
        n_jobs=1,
        random_state=20261215,
    )
    encoded = encoder.fit_transform(X, y)
    row = encoder.feature_diagnostics().iloc[0]
    auc = roc_auc_score(y, encoded[:, 0])
    auc = max(float(auc), 1.0 - float(auc))

    assert row["binning_method"] == "optimal_merge_oof"
    assert row["binning_trend"] == "none"
    assert row["n_bins"] >= 6
    assert auc >= 0.75
    if native_available():
        assert row["binning_engine"] == "rust_native_oof"
        assert row["native_error"] is None



def test_separable_signal_relaxes_guardrails_before_using_null_model():
    n = 4000
    values = np.linspace(-3.0, 3.0, n, dtype=np.float64)
    y = (values > 1.2).astype(np.int8)
    fold_ids = np.arange(n, dtype=np.int32) % 5

    result = fit_binary_optimal_woe(
        values,
        y,
        fold_ids,
        candidate_bin_counts=[2, 3, 4, 6, 8, 12, 16, 20],
        alphas=[0.5, 2.0],
        woe_clip=8.0,
        bin_penalty=0.0002,
        prebin_count=64,
        has_missing=False,
        min_bin_fraction=0.01,
        min_events=5,
        min_nonevents=5,
    )

    auc = roc_auc_score(y, result["oof"])
    auc = max(float(auc), 1.0 - float(auc))
    assert result["n_bins"] >= 2
    assert bool(result["guardrails_relaxed"])
    assert auc >= 0.99
    assert result["quality"] >= 0.90


def test_python_fallback_relaxes_before_null_model():
    n = 2500
    values = np.linspace(-3.0, 3.0, n, dtype=np.float64)
    y = (values > 1.2).astype(np.int8)
    fold_ids = np.arange(n, dtype=np.int32) % 5

    result = _fit_binary_optimal_woe_python(
        values,
        y,
        fold_ids,
        [2, 3, 4, 6, 8, 12],
        [0.5, 2.0],
        8.0,
        0.0002,
        64,
        False,
        min_bin_fraction=0.01,
        min_events=5,
        min_nonevents=5,
    )

    auc = roc_auc_score(y, result["oof"])
    auc = max(float(auc), 1.0 - float(auc))
    assert result["n_bins"] >= 2
    assert bool(result["guardrails_relaxed"])
    assert auc >= 0.99


def test_optimal_binning_uses_one_bin_null_model_when_a_fold_cannot_split():
    n = 500
    fold_ids = np.arange(n, dtype=np.int32) % 5
    values = np.zeros(n, dtype=np.float64)
    varied = np.flatnonzero(fold_ids == 0)
    values[varied] = np.linspace(1.0, 3.0, len(varied))
    y = (np.arange(n) % 2).astype(np.int8)

    result = fit_binary_optimal_woe(
        values,
        y,
        fold_ids,
        candidate_bin_counts=[2, 3, 4, 6],
        alphas=[0.5, 2.0],
        woe_clip=8.0,
        bin_penalty=0.0002,
        prebin_count=32,
        has_missing=False,
        min_bin_fraction=0.01,
        min_events=5,
        min_nonevents=5,
    )

    assert 1 in result["candidate_bins"]
    assert result["n_bins"] >= 1
    assert np.isfinite(result["oof"]).all()
    assert np.isfinite(result["loss"])
    assert np.isfinite(result["baseline_loss"])
