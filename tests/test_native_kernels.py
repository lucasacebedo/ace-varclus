"""Parity of the Rust categorical, binning, and Gram kernels against NumPy."""

import numpy as np
import pandas as pd
import pytest

import varclus_ace._native_kernels as kernels
from varclus_ace._backend import _python_correlation, correlation_matrix
from varclus_ace._native_kernels import (
    assign_transform_codes,
    categorical_codes,
    categorical_codes_reference,
    categorical_codes_rust,
    native_kernels_available,
    numeric_codes,
    numeric_codes_reference,
    numeric_codes_rust,
)
from varclus_ace._preprocessing_types import _MISSING, _RARE, _VALUE_PREFIX

pytestmark = pytest.mark.skipif(not native_kernels_available(), reason="native extension is not built")


def _assert_codes(actual, expected):
    codes, mapping, n_bins = actual
    ref_codes, ref_mapping, ref_bins = expected
    np.testing.assert_array_equal(codes, ref_codes)
    assert mapping == ref_mapping
    assert n_bins == ref_bins


def _assert_bins(actual, expected):
    codes, edges, n_bins, missing = actual
    ref_codes, ref_edges, ref_bins, ref_missing = expected
    np.testing.assert_array_equal(codes, ref_codes)
    np.testing.assert_array_equal(edges, ref_edges)
    assert n_bins == ref_bins
    assert missing == ref_missing


def test_categorical_strings_match_pandas_reference():
    rng = np.random.default_rng(3)
    labels = rng.choice(["web", "branch", "partner", "app"], size=4_000)
    labels = labels.astype(object)
    labels[rng.random(4_000) < 0.05] = None
    labels[rng.random(4_000) < 0.02] = np.nan
    series = pd.Series(labels)
    kwargs = dict(min_category_count=2, rare_category_fraction=0.005, max_categories=256)
    reference = categorical_codes_reference(series, **kwargs)
    _assert_codes(categorical_codes_rust(series, **kwargs), reference)
    _assert_codes(categorical_codes(series, **kwargs), reference)


def test_categorical_tie_order_truncation_and_forced_missing():
    values = ["m"] * 4 + ["z"] * 4 + ["a"] * 4 + ["__ACE_MISSING__"] + ["rare"] * 2
    series = pd.Series(values, dtype=object)
    kwargs = dict(min_category_count=1, rare_category_fraction=0.0, max_categories=4)
    reference = categorical_codes_reference(series, **kwargs)
    _assert_codes(categorical_codes_rust(series, **kwargs), reference)
    assert list(reference[1])[:3] == ["m", "z", "a"] or "__ACE_MISSING__" in reference[1]


def test_categorical_rare_threshold_keeps_missing_level():
    values = ["a"] * 5 + ["b"] * 4 + ["c"] * 3 + ["d"] + [None]
    series = pd.Series(values, dtype=object)
    kwargs = dict(min_category_count=3, rare_category_fraction=0.0, max_categories=256)
    _assert_codes(
        categorical_codes_rust(series, **kwargs),
        categorical_codes_reference(series, **kwargs),
    )


def test_categorical_integer_bool_and_empty_series_match():
    kwargs = dict(min_category_count=1, rare_category_fraction=0.0, max_categories=32)
    integer = pd.Series(np.array([1, 1, 2, 3, 2], dtype=np.int64))
    boolean = pd.Series([True, False, True, True])
    empty = pd.Series([], dtype=object)
    only_missing = pd.Series([None, np.nan, None], dtype=object)
    for series in (integer, boolean, empty, only_missing):
        _assert_codes(
            categorical_codes_rust(series, **kwargs),
            categorical_codes_reference(series, **kwargs),
        )


def test_categorical_high_cardinality_pool():
    rng = np.random.default_rng(11)
    labels = np.array([f"id-{i % 1500}" for i in range(8_000)], dtype=object)
    labels = labels[rng.permutation(labels.size)]
    series = pd.Series(labels)
    kwargs = dict(min_category_count=1, rare_category_fraction=0.0, max_categories=17)
    _assert_codes(
        categorical_codes_rust(series, **kwargs),
        categorical_codes_reference(series, **kwargs),
    )


@pytest.mark.parametrize(
    "mapping",
    [
        {_VALUE_PREFIX + "a": 0},
        {_VALUE_PREFIX + "a": 0, _RARE: 1},
        {_VALUE_PREFIX + "a": 0, _MISSING: 1, _RARE: 2},
    ],
)
def test_native_transform_codes_match_pandas_unknown_and_missing(mapping, monkeypatch):
    normalized = pd.Series(
        [_VALUE_PREFIX + "a", _VALUE_PREFIX + "unseen", _MISSING],
        dtype="string",
    )
    native = assign_transform_codes(normalized, mapping)
    monkeypatch.setattr(kernels, "_USE_RUST_CATEGORICAL", False)
    reference = assign_transform_codes(normalized, mapping)
    np.testing.assert_array_equal(native, reference)


def test_numeric_bins_match_numpy_quantile_and_searchsorted():
    rng = np.random.default_rng(19)
    values = rng.normal(size=12_000)
    values[rng.random(values.size) < 0.04] = np.nan
    values[::400] = np.inf
    values[10:30] = 0.0
    for bins in (1, 2, 4, 7, 12, 20):
        for tuning in (100, 50_000):
            kwargs = dict(tuning_sample_size=tuning, random_state=19)
            reference = numeric_codes_reference(values, bins, **kwargs)
            _assert_bins(numeric_codes_rust(values, bins, **kwargs), reference)
            _assert_bins(numeric_codes(values, bins, **kwargs), reference)


def test_numeric_constant_empty_and_single_rows_match():
    kwargs = dict(tuning_sample_size=32, random_state=1)
    cases = [
        np.array([np.nan, np.inf, -np.inf]),
        np.array([3.0, 3.0, 3.0]),
        np.array([3.0, np.nan]),
        np.array([1.5]),
        np.array([], dtype=np.float64),
        np.array([0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 9.0]),
    ]
    for values in cases:
        reference = numeric_codes_reference(values, 4, **kwargs)
        _assert_bins(numeric_codes_rust(values, 4, **kwargs), reference)


def test_rust_correlation_matches_numpy_gram():
    from varclus_ace import _native

    rng = np.random.default_rng(5)
    matrix = rng.normal(size=(800, 12))
    matrix[:, 3] = 4.0
    reference = _python_correlation(matrix)
    scalar = np.asarray(_native.correlation_cpu(matrix), dtype=np.float64)
    np.testing.assert_allclose(scalar, reference, rtol=1e-10, atol=1e-10)
    wide = rng.normal(size=(5_000, 24))
    reference_wide = _python_correlation(wide)
    auto, decision = correlation_matrix(wide, backend="auto")
    np.testing.assert_allclose(auto, reference_wide, rtol=1e-10, atol=1e-10)
    assert decision.actual == "python"


def test_native_cpu_correlation_accepts_fortran_order():
    from varclus_ace import _native

    rng = np.random.default_rng(42)
    values = np.asfortranarray(rng.normal(size=(500, 7)))
    assert values.flags.f_contiguous and not values.flags.c_contiguous

    actual = np.asarray(_native.correlation_cpu(values), dtype=np.float64)
    np.testing.assert_allclose(actual, _python_correlation(values), rtol=1e-10, atol=1e-10)


def test_native_gpu_correlation_handles_extreme_scales_and_fortran_order():
    from varclus_ace import _native, gpu_info

    if not gpu_info()["available"]:
        pytest.skip("No hardware GPU adapter in this runner")

    for scale in (np.float32(1e10), np.float32(1e-9)):
        row = np.asarray([scale, -scale, scale, -scale], dtype=np.float32)
        values = np.asfortranarray(np.column_stack((row, row)))
        assert values.flags.f_contiguous and not values.flags.c_contiguous

        actual = np.asarray(_native.correlation_gpu(values), dtype=np.float64)
        np.testing.assert_allclose(actual, np.ones((2, 2)), rtol=1e-4, atol=1e-4)


def test_tiny_gram_stays_on_rust_and_matches():
    rng = np.random.default_rng(6)
    matrix = rng.normal(size=(300, 8))
    reference = _python_correlation(matrix)
    auto, decision = correlation_matrix(matrix, backend="auto")
    np.testing.assert_allclose(auto, reference, rtol=1e-10, atol=1e-10)
    assert decision.actual == "rust"
