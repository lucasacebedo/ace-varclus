import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from varclus_ace import MixedDataEncoder, native_available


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



def test_native_supervised_encoders_cover_categorical_binary_multiclass_and_regression():
    if not native_available():
        pytest.skip("native extension is not installed")

    X, y = _binary_frame(n=500, seed=711)
    binary = MixedDataEncoder(optimization="fast", n_jobs=1, random_state=711)
    binary.fit_transform(X, y)
    binary_diag = binary.feature_diagnostics()
    categorical = binary_diag.loc[binary_diag["kind"].eq("categorical")]
    assert len(categorical) > 0
    assert categorical["native_supervised_encoding"].fillna(False).all()

    rng = np.random.default_rng(712)
    multi_X = pd.DataFrame(
        {
            "cat": rng.choice(["a", "b", "c", "d"], size=600),
            "cat2": rng.choice(["x", "y", "z"], size=600),
        }
    )
    multi_y = rng.integers(0, 3, size=600)
    multi = MixedDataEncoder(optimization="fast", n_jobs=1, random_state=712)
    multi.fit_transform(multi_X, multi_y)
    assert multi.feature_diagnostics()["native_supervised_encoding"].fillna(False).all()

    reg_X = pd.DataFrame(
        {
            "cat": rng.choice(["low", "mid", "high"], size=600),
            "cat2": rng.choice(["north", "south"], size=600),
        }
    )
    reg_y = (
        (reg_X["cat"] == "high").to_numpy(dtype=float)
        + rng.normal(scale=0.2, size=600)
    )
    reg = MixedDataEncoder(optimization="fast", n_jobs=1, random_state=713)
    reg.fit_transform(reg_X, reg_y)
    assert reg.feature_diagnostics()["native_supervised_encoding"].fillna(False).all()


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


def test_selected_feature_transform_matches_full_transform_slice():
    X, y = _binary_frame(n=320, seed=301)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1, random_state=301)
    encoder.fit(X, y)
    sample = X.head(37)
    selected = np.asarray([0, 2, 4], dtype=np.int64)

    full = encoder.transform(sample)
    expected_columns = np.flatnonzero(np.isin(encoder.feature_groups_, selected))
    expected = full[:, expected_columns]
    actual = encoder.transform_feature_indices(sample, selected)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


def test_selected_feature_transform_rejects_invalid_indices():
    X, y = _binary_frame(n=160, seed=302)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1).fit(X, y)

    with pytest.raises(IndexError, match="out-of-range"):
        encoder.transform_feature_indices(X.head(), [X.shape[1]])
    with pytest.raises(ValueError, match="duplicates"):
        encoder.transform_feature_indices(X.head(), [0, 0])


def test_preprocessor_caches_exact_input_profile_during_fit():
    X = pd.DataFrame(
        {
            "numeric": [1.0, 1.0, np.inf, np.nan, 2.0, 2.0],
            "category": ["a", "a", "b", None, "b", "c"],
            "constant": [7] * 6,
        }
    )
    y = np.asarray([0, 1, 0, 1, 0, 1])
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1).fit(X, y)

    profile = encoder.input_profile_.set_index("feature")
    assert profile.loc["numeric", "n_unique"] == 2
    assert profile.loc["numeric", "missing_rate"] == pytest.approx(2 / 6)
    assert not bool(profile.loc["numeric", "all_missing"])
    assert profile.loc["category", "n_unique"] == 3
    assert profile.loc["category", "missing_rate"] == pytest.approx(1 / 6)
    assert bool(profile.loc["constant", "constant"])


def test_categorical_normalization_is_reused_without_changing_encoding(monkeypatch):
    X, y = _binary_frame(n=360, seed=401)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1, random_state=401)
    calls = 0
    original = encoder._normalize_categorical

    def counted(series):
        nonlocal calls
        calls += 1
        return original(series)

    monkeypatch.setattr(encoder, "_normalize_categorical", counted)
    transformed = encoder.fit_transform(X, y)

    categorical_count = sum(
        kind == "categorical"
        for kind in encoder.feature_kinds_.values()
    )
    assert calls == categorical_count
    assert np.isfinite(transformed).all()


def test_normalized_categorical_fast_path_matches_public_code_path():
    X, y = _binary_frame(n=320, seed=402)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=1, random_state=402)
    encoder.fit(X, y)
    series = X["channel"]
    normalized = encoder._normalize_categorical(series)

    codes_a, mapping_a, bins_a = encoder._make_categorical_codes(series)
    codes_b, mapping_b, bins_b = encoder._make_categorical_codes_from_normalized(
        normalized
    )

    assert mapping_a == mapping_b
    assert bins_a == bins_b
    np.testing.assert_array_equal(codes_a, codes_b)


def test_finite_numeric_candidate_reuse_matches_public_helper():
    values = np.asarray([1.0, 2.0, np.nan, np.inf, -np.inf, 3.0, 4.0])
    encoder = MixedDataEncoder(optimization="fast")
    encoder.optimization_ = "fast"
    finite = values[np.isfinite(values)]

    assert encoder._candidate_bin_counts_from_finite(
        finite
    ) == encoder._candidate_bin_counts(values)


def test_safe_categorical_code_fast_path_matches_reference_encoder(monkeypatch):
    rng = np.random.default_rng(501)
    n = 900
    X = pd.DataFrame(
        {
            "cat": pd.Categorical(
                rng.choice(["a", "b", "c", "d"], size=n),
                categories=["a", "b", "c", "d"],
            ),
            "x": rng.normal(size=n),
        }
    )
    X.loc[rng.choice(n, 30, replace=False), "cat"] = None
    y = (X["x"].to_numpy() + rng.normal(scale=0.8, size=n) > 0).astype(int)

    fast = MixedDataEncoder(
        optimization="fast",
        n_jobs=1,
        random_state=501,
    )
    reference = MixedDataEncoder(
        optimization="fast",
        n_jobs=1,
        random_state=501,
    )
    monkeypatch.setattr(
        reference,
        "_try_fast_categorical_codes",
        lambda series: None,
    )

    actual = fast.fit_transform(X, y)
    expected = reference.fit_transform(X, y)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert fast.feature_states_[0].quality == pytest.approx(
        reference.feature_states_[0].quality
    )


def test_categorical_fast_path_falls_back_when_rare_pooling_is_needed():
    X = pd.Series(
        pd.Categorical(["common"] * 100 + ["rare"]),
        name="cat",
    )
    encoder = MixedDataEncoder(
        min_category_count=2,
        rare_category_fraction=0.0,
        optimization="fast",
    )

    assert encoder._try_fast_categorical_codes(X) is None


def test_categorical_fast_path_falls_back_when_cardinality_exceeds_limit():
    X = pd.Series(
        pd.Categorical([f"c{i}" for i in range(20)] * 5),
        name="cat",
    )
    encoder = MixedDataEncoder(
        max_categories=8,
        min_category_count=1,
        rare_category_fraction=0.0,
        optimization="fast",
    )

    assert encoder._try_fast_categorical_codes(X) is None


def test_categorical_transform_lut_matches_string_mapping_with_rare_and_missing():
    series = pd.Series(
        pd.Categorical(
            ["a", "b", None, "rare", "a", "new"],
            categories=["a", "b", "rare", "new"],
        )
    )
    encoder = MixedDataEncoder(optimization="fast")
    normalized = encoder._normalize_categorical(series)
    from varclus_ace._preprocessing_types import _MISSING, _RARE, _VALUE_PREFIX

    mapping = {
        f"{_VALUE_PREFIX}a": 0,
        f"{_VALUE_PREFIX}b": 1,
        _MISSING: 2,
        _RARE: 3,
    }

    fast = encoder._categorical_transform_codes(
        series,
        mapping,
        prefixed=True,
    )
    rare_code = mapping[_RARE]
    reference = normalized.map(mapping).fillna(rare_code).to_numpy(
        dtype=np.int32,
        copy=False,
    )

    np.testing.assert_array_equal(fast, reference)


def test_categorical_transform_lut_preserves_unknown_without_rare_bucket():
    train = pd.Series(pd.Categorical(["a", "b", "a"]))
    test_series = pd.Series(
        pd.Categorical(["a", "c", None], categories=["a", "b", "c"])
    )
    encoder = MixedDataEncoder(
        optimization="fast",
        min_category_count=1,
        rare_category_fraction=0.0,
    )
    normalized = encoder._normalize_categorical(train)
    _, mapping, _ = encoder._make_categorical_codes_from_normalized(normalized)

    codes = encoder._categorical_transform_codes(
        test_series,
        mapping,
        prefixed=True,
    )

    from varclus_ace._preprocessing_types import _VALUE_PREFIX

    assert codes[0] == mapping[f"{_VALUE_PREFIX}a"]
    assert codes[1] == -1
    assert codes[2] == -1



def test_sampled_oof_materialization_preserves_fitted_state_and_rows():
    rng = np.random.default_rng(20261209)
    n = 4000
    X = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=n)),
        }
    )
    y = (X["x"].to_numpy() + rng.normal(scale=0.5, size=n) > 0).astype(int)
    rows = np.sort(rng.choice(n, size=700, replace=False))

    full_encoder = MixedDataEncoder(
        optimization="fast",
        n_jobs=1,
        random_state=17,
    )
    full = full_encoder.fit_transform(X, y)

    sampled_encoder = MixedDataEncoder(
        optimization="fast",
        n_jobs=1,
        random_state=17,
    )
    sampled = sampled_encoder.fit_transform_rows(X, y, rows)

    np.testing.assert_allclose(sampled, full[rows], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        sampled_encoder.original_feature_quality_,
        full_encoder.original_feature_quality_,
        rtol=1e-12,
        atol=1e-12,
    )
    assert sampled_encoder.get_feature_names_out().tolist() == (
        full_encoder.get_feature_names_out().tolist()
    )
