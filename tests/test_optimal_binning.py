import numpy as np
import pandas as pd

from varclus_ace import MixedDataEncoder, VarClusACE, native_available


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
    assert row["binning_method"] in {"quantile_screened", "native_screened"}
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
    assert row["n_bins"] <= 8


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


def test_native_optimal_binning_is_used_and_monotonic_when_available():
    X, y = _binary_signal(n=4000)
    encoder = MixedDataEncoder(
        optimization="balanced",
        integer_as_categorical=False,
        optimal_screening_threshold=0.0,
        n_jobs=1,
        random_state=17,
    )
    transformed = encoder.fit_transform(X, y)
    diagnostics = encoder.feature_diagnostics().set_index("feature")
    row = diagnostics.loc["x"]
    if native_available():
        assert bool(row.get("native_optimal_binning", False))
        assert row["binning_method"] in {"optimal_merge_oof", "native_screened"}
        assert bool(row["monotonic"])
        assert row["monotonic_trend"] in {"increasing", "decreasing"}
        assert np.isfinite(transformed).all()


def test_native_optimal_binning_handles_missing_as_learned_bin():
    X, y = _binary_signal(n=3000)
    X.loc[X.index[:120], "x"] = np.nan
    y[:120] = 1
    encoder = MixedDataEncoder(
        optimization="balanced",
        integer_as_categorical=False,
        optimal_screening_threshold=0.0,
        n_jobs=1,
        random_state=23,
    )
    encoded = encoder.fit_transform(X, y)
    row = encoder.feature_diagnostics().set_index("feature").loc["x"]
    assert bool(row["missing_bin"])
    assert np.isfinite(encoded).all()
    table = encoder.binning_table(X, y, "x")
    missing = table.loc[table["interval"].eq("MISSING")]
    assert len(missing) == 1
    assert int(missing.iloc[0]["events"]) == int(y[:120].sum())
