import warnings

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


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_datetime_values_use_epoch_days_at_every_pandas_resolution(unit):
    series = pd.Series(
        np.array(
            [
                np.datetime64("1970-01-01T00:00:00", unit),
                np.datetime64("1970-01-02T12:00:00", unit),
                np.datetime64("NaT", unit),
            ]
        )
    )
    encoder = MixedDataEncoder()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = encoder._numeric_values(series, "datetime")

    np.testing.assert_allclose(values[:2], [0.0, 1.5])
    assert np.isnan(values[2])


def test_datetime_values_normalize_mixed_timezones_to_utc():
    series = pd.Series(
        [
            "1970-01-01T00:00:00+00:00",
            "1970-01-01T01:00:00+01:00",
            "1970-01-02T00:00:00-03:00",
            None,
        ]
    )
    encoder = MixedDataEncoder()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = encoder._numeric_values(series, "datetime")

    np.testing.assert_allclose(values[:3], [0.0, 0.0, 1.125])
    assert np.isnan(values[3])


def test_transform_accepts_reordered_dataframe_and_numpy_without_name_warning():
    frame = pd.DataFrame({"first": np.arange(60.0), "second": np.arange(60.0) ** 2})
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1).fit(frame)
    expected = encoder.transform(frame)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reordered = encoder.transform(frame[["second", "first"]])
        array = encoder.transform(frame.to_numpy())

    np.testing.assert_array_equal(reordered, expected)
    np.testing.assert_array_equal(array, expected)
    assert not caught

    duplicate = frame.copy()
    duplicate.columns = ["first", "first"]
    with pytest.raises(ValueError, match="Duplicate column names"):
        encoder.transform(duplicate)
    with pytest.raises(ValueError, match="missing fitted columns"):
        encoder.transform(frame.rename(columns={"second": "other"}))


def test_transform_with_integer_dataframe_columns_has_no_feature_name_warning():
    frame = pd.DataFrame({0: np.arange(60.0), 1: np.arange(60.0) ** 2})
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1).fit(frame)
    expected = encoder.transform(frame)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reordered = encoder.transform(frame[[1, 0]])
        array = encoder.transform(frame.to_numpy())

    np.testing.assert_array_equal(reordered, expected)
    np.testing.assert_array_equal(array, expected)
    assert not caught


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_bins": True},
        {"max_categories": True},
        {"min_category_count": True},
        {"cv": True},
        {"tuning_sample_size": True},
        {"n_jobs": True},
        {"rare_category_fraction": True},
        {"optimization": "invalid"},
        {"integer_as_categorical": 1},
        {"add_missing_indicators": 0},
        {"smoothing": np.nan},
        {"smoothing": np.inf},
        {"woe_clip": np.nan},
        {"woe_clip": np.inf},
    ],
)
def test_invalid_preprocessing_parameters_fail_before_fit(kwargs):
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError):
        MixedDataEncoder(**kwargs).fit(X, y)


def test_fit_does_not_materialize_discarded_training_transform(monkeypatch):
    X, y = _binary_frame(n=240)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("fit() must not materialize a discarded full training transform")

    monkeypatch.setattr(encoder, "_transform_feature", fail_if_called)
    returned = encoder.fit(X, y)

    assert returned is encoder
    assert hasattr(encoder, "feature_states_")


def test_column_vector_target_is_normalized_to_one_dimension():
    X, y = _binary_frame(n=240)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)
    transformed = encoder.fit_transform(X, y[:, None])

    assert encoder.target_type_ == "binary"
    assert transformed.shape[0] == len(X)
    assert np.isfinite(transformed).all()


def test_multioutput_regression_reduces_to_first_target():
    rng = np.random.default_rng(202)
    n = 240
    x = rng.normal(size=n)
    X = pd.DataFrame({"x": x, "cat": rng.choice(["a", "b"], size=n)})
    y = np.column_stack([
        x + rng.normal(scale=0.1, size=n),
        -x + rng.normal(scale=0.1, size=n),
    ])
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)

    with pytest.warns(RuntimeWarning, match="first target"):
        transformed = encoder.fit_transform(X, y)

    assert encoder.target_type_ == "continuous"
    assert transformed.shape == X.shape
    assert np.isfinite(transformed).all()


def test_multiclass_target_alias_is_not_silently_treated_as_woe():
    rng = np.random.default_rng(203)
    X = pd.DataFrame({"x": rng.normal(size=120)})
    y = np.tile([0, 1, 2], 40)
    encoder = MixedDataEncoder(encoding="target", optimization="fast", n_jobs=1)

    with pytest.raises(ValueError, match="multiclass_woe"):
        encoder.fit(X, y)


def test_internal_category_sentinels_cannot_collide_with_user_values():
    from varclus_ace._preprocessing_types import _MISSING, _RARE, _VALUE_PREFIX

    values = [None, _MISSING, _RARE, "normal"] * 40
    X = pd.DataFrame({"cat": values})
    y = np.tile([0, 1, 0, 1], 40)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)
    encoder.fit(X, y)

    mapping = encoder.feature_states_[0].category_to_bin
    assert mapping is not None
    assert _MISSING in mapping
    assert _RARE not in mapping
    assert _VALUE_PREFIX + _MISSING in mapping
    assert _VALUE_PREFIX + _RARE in mapping
    transformed = encoder.transform(pd.DataFrame({"cat": ["never-seen", _RARE, None]}))
    assert np.isfinite(transformed).all()


def test_feature_override_by_position_works_with_integer_dataframe_columns():
    X = pd.DataFrame({10: [0, 1, 0, 1] * 30, 20: np.arange(120, dtype=float)})
    y = np.tile([0, 1], 60)
    encoder = MixedDataEncoder(
        categorical_features=[0],
        optimization="fast",
        n_jobs=1,
    )
    encoder.fit(X, y)

    assert encoder.feature_kinds_[10] == "categorical"
    assert encoder.feature_kinds_[20] == "numerical"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_jobs": 0}, "n_jobs"),
        ({"tuning_sample_size": 1}, "tuning_sample_size"),
        ({"output_dtype": "int32"}, "floating"),
        ({"max_categories": 2.5}, "max_categories"),
        ({"cv": 2.5}, "cv"),
    ],
)
def test_invalid_preprocessing_parameters_fail_early(kwargs, match):
    X, y = _binary_frame(n=80)
    encoder = MixedDataEncoder(optimization="fast", **kwargs)

    with pytest.raises(ValueError, match=match):
        encoder.fit(X, y)


def test_regression_diagnostics_report_loss_in_consistent_units():
    rng = np.random.default_rng(204)
    n = 220
    x = rng.normal(size=n)
    X = pd.DataFrame({"x": x})
    y = 2.0 * x + rng.normal(scale=0.2, size=n)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1)
    encoder.fit_transform(X, y)

    row = encoder.feature_diagnostics().iloc[0]
    assert row["oof_loss"] == pytest.approx(row["raw_loss"])
    assert row["oof_baseline_loss"] > 0.0


def test_new_missing_does_not_fall_into_existing_rare_bucket():
    from varclus_ace._preprocessing_types import _RARE

    X = pd.DataFrame({"cat": ["a"] * 80 + ["b"] * 10 + ["c"] * 10})
    y = np.asarray([0] * 80 + [1] * 20)
    encoder = MixedDataEncoder(
        max_categories=2,
        min_category_count=1,
        rare_category_fraction=0.0,
        optimization="fast",
        n_jobs=1,
    )
    encoder.fit(X, y)

    state = encoder.feature_states_[0]
    assert state.category_to_bin is not None
    rare_code = state.category_to_bin[_RARE]
    rare_value = float(np.asarray(state.full_encoding)[rare_code])

    transformed = encoder.transform(pd.DataFrame({"cat": [None, "never-seen"]}))

    assert transformed[0, 0] == pytest.approx(float(state.unknown_encoding[0]))
    assert transformed[1, 0] == pytest.approx(rare_value)


def test_transform_selected_matches_full_and_skips_unselected_features(monkeypatch):
    n = 90
    X = pd.DataFrame(
        {
            "keep_numeric": np.arange(n, dtype=float),
            "skip": np.linspace(0.0, 1.0, n),
            "keep_category": np.resize(["a", "b", "c"], n),
        }
    )
    y = np.resize([0, 1, 2], n)
    encoder = MixedDataEncoder(optimization="fast", cv=3, n_jobs=1)
    encoder.fit(X, y)

    probe = X.iloc[:6].copy()
    probe.loc[0, "keep_category"] = "unseen"
    probe.loc[1, "keep_category"] = None
    full = encoder.transform(probe)
    expected = full[:, np.isin(encoder.feature_groups_, [0, 2])]
    original_transform_feature = encoder._transform_feature

    def selected_only(series, state):
        assert state.name != "skip"
        return original_transform_feature(series, state)

    monkeypatch.setattr(encoder, "_transform_feature", selected_only)
    selected = encoder._transform_selected(probe, [0, 2])
    np.testing.assert_array_equal(selected, expected)


def test_empty_training_input_is_rejected_early():
    encoder = MixedDataEncoder()
    X = pd.DataFrame({"x": pd.Series(dtype=float)})
    y = np.asarray([], dtype=int)

    with pytest.raises(ValueError, match="at least one training row"):
        encoder.fit(X, y)


def test_auto_candidate_grids_preserve_balanced_and_thorough_quality_modes():
    values = np.linspace(-1.0, 1.0, 500)

    balanced = MixedDataEncoder(optimization="balanced")
    balanced.optimization_ = "balanced"
    assert balanced._candidate_bin_counts(values) == [4, 8, 9, 12, 20]

    thorough = MixedDataEncoder(optimization="thorough")
    thorough.optimization_ = "thorough"
    assert thorough._candidate_bin_counts(values) == [3, 4, 6, 8, 9, 12, 16, 20, 32]
