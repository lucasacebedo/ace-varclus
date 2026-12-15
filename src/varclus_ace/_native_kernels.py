"""NumPy reference kernels and the Rust candidates measured against them.

``cluster_variables`` builds its correlation with :func:`varclus_ace._backend.correlation_matrix`.
``_safe_correlation`` is the same population formula and is not on that path.
Categorical pooling and numeric bin edges stay on these helpers so the Rust
extension can replace a kernel only when it matches the reference and is faster.
"""

from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd

from ._preprocessing_types import _MISSING, _RARE

try:
    from . import _native
except ImportError:
    _native = None

# Measured on Linux x86_64, CPython 3.12, NumPy 2.5.5, pandas 3.1.2, Rust 1.87 release.
# See benchmarks/results/native_kernels_2026-12-07.json.
# Categorical pooling and numeric binning matched the reference and were faster.
# The Rust Gram product was faster only for tiny matrices. NumPy BLAS won from
# roughly 20 columns or a few thousand rows upward, including 500_000×20.
_USE_RUST_CATEGORICAL = True
_USE_RUST_NUMERIC = True
_RUST_GRAM_MAX_ROWS = 3_000
_RUST_GRAM_MAX_COLUMNS = 16


def native_kernels_available() -> bool:
    return _native is not None


def prefer_rust_gram(rows: int, cols: int) -> bool:
    """Return whether automatic correlation should use the Rust Gram product.

    The cutoff is the region where Rust pair-dots beat NumPy BLAS on the
    recorded machine and still matched the reference within 1e-10. Larger
    products stay on NumPy. ``backend="rust"`` still forces the native kernel.
    """
    if _native is None:
        return False
    return rows <= _RUST_GRAM_MAX_ROWS and cols <= _RUST_GRAM_MAX_COLUMNS


def _categorical_mapping(
    normalized: pd.Series,
    *,
    min_category_count: int,
    rare_category_fraction: float,
    max_categories: int,
    n_rows: int,
) -> dict[str, int]:
    """Build the deterministic categorical mapping used by the Rust kernel.

    Categories rank by frequency descending, then lexical value ascending.
    This removes pandas-build-dependent tie ordering while preserving missing
    and rare pooling semantics.
    """
    counts = normalized.value_counts(dropna=False)
    minimum = max(min_category_count, int(ceil(rare_category_fraction * n_rows)))
    ranked = sorted(
        (
            (str(value), int(count))
            for value, count in counts.items()
            if count >= minimum or str(value) == _MISSING
        ),
        key=lambda item: (-item[1], item[0]),
    )
    max_explicit = max(1, max_categories - 1)
    keep = [value for value, _ in ranked[:max_explicit]]
    if _MISSING in {str(value) for value in counts.index} and _MISSING not in keep:
        if keep:
            keep[-1] = _MISSING
        else:
            keep = [_MISSING]
        keep = [
            value
            for value, _ in sorted(
                ((value, int(counts.loc[value])) for value in keep),
                key=lambda item: (-item[1], item[0]),
            )
        ]
    has_rare = len(keep) < counts.size
    categories = list(dict.fromkeys(keep))
    if has_rare:
        categories.append(_RARE)
    return {str(value): idx for idx, value in enumerate(categories)}


def categorical_codes_reference(
    series: pd.Series,
    *,
    min_category_count: int,
    rare_category_fraction: float,
    max_categories: int,
) -> tuple[np.ndarray, dict[str, int], int]:
    normalized = series.astype("string").fillna(_MISSING)
    mapping = _categorical_mapping(
        normalized,
        min_category_count=min_category_count,
        rare_category_fraction=rare_category_fraction,
        max_categories=max_categories,
        n_rows=len(series),
    )
    rare_code = mapping.get(_RARE, -1)
    mapped = normalized.map(mapping)
    if rare_code < 0 and mapped.isna().any():
        mapping[_RARE] = len(mapping)
        rare_code = mapping[_RARE]
    codes = mapped.fillna(rare_code).to_numpy(dtype=np.int32, copy=False)
    return codes, mapping, len(mapping)


def _normalized_object_array(series: pd.Series) -> np.ndarray:
    values = series.astype("string").fillna(_MISSING).to_numpy(dtype=object, copy=False)
    return np.ascontiguousarray(values, dtype=object)


def categorical_codes_rust(
    series: pd.Series,
    *,
    min_category_count: int,
    rare_category_fraction: float,
    max_categories: int,
) -> tuple[np.ndarray, dict[str, int], int]:
    """Count, rank, pool, and assign categorical levels in Rust.

    Frequency ties are deterministic across platforms: count descending, then
    lexical value ascending. Python only normalizes pandas missing/string values
    before handing one contiguous object array to the native engine.
    """
    if _native is None:
        raise RuntimeError("native extension is not installed")
    if not isinstance(series, pd.Series):
        series = pd.Series(series)
    normalized = series.astype("string").fillna(_MISSING)
    array = np.ascontiguousarray(
        normalized.to_numpy(dtype=object, copy=False),
        dtype=object,
    )
    codes, categories = _native.fit_categorical_codes(
        array,
        int(min_category_count),
        float(rare_category_fraction),
        int(max_categories),
        _MISSING,
        _RARE,
    )
    mapping = {str(value): index for index, value in enumerate(categories)}
    return np.asarray(codes, dtype=np.int32), mapping, len(mapping)


def assign_mapped_codes(normalized: pd.Series, mapping: dict[str, int]) -> np.ndarray:
    """Assign row codes for a mapping that the caller already ranked.

    Rust only walks the rows. The Python path keeps the same rare-bucket
    fallback when a value is absent from the mapping.
    """
    rare_code = mapping.get(_RARE, -1)
    if _USE_RUST_CATEGORICAL and _native is not None:
        try:
            array = np.ascontiguousarray(
                normalized.to_numpy(dtype=object, copy=False),
                dtype=object,
            )
            codes = _native.assign_categorical_codes(array, list(mapping), _RARE)
            return np.asarray(codes, dtype=np.int32)
        except Exception:
            pass
    mapped = normalized.map(mapping)
    if rare_code < 0 and mapped.isna().any():
        mapping[_RARE] = len(mapping)
        rare_code = mapping[_RARE]
        mapped = normalized.map(mapping)
    return mapped.fillna(rare_code).to_numpy(dtype=np.int32, copy=False)


def categorical_codes(
    series: pd.Series,
    *,
    min_category_count: int,
    rare_category_fraction: float,
    max_categories: int,
) -> tuple[np.ndarray, dict[str, int], int]:
    if _USE_RUST_CATEGORICAL and _native is not None:
        try:
            return categorical_codes_rust(
                series,
                min_category_count=min_category_count,
                rare_category_fraction=rare_category_fraction,
                max_categories=max_categories,
            )
        except Exception:
            pass
    return categorical_codes_reference(
        series,
        min_category_count=min_category_count,
        rare_category_fraction=rare_category_fraction,
        max_categories=max_categories,
    )


def numeric_codes_reference(
    values: np.ndarray,
    requested_bins: int,
    *,
    tuning_sample_size: int,
    random_state: int | None,
) -> tuple[np.ndarray, np.ndarray, int, int | None]:
    finite_mask = np.isfinite(values)
    finite = values[finite_mask]
    if finite.size == 0:
        return (np.zeros(values.size, dtype=np.int32), np.asarray([], dtype=np.float64), 1, 0)
    if requested_bins <= 1 or float(np.min(finite)) == float(np.max(finite)):
        codes = np.zeros(values.size, dtype=np.int32)
        if (~finite_mask).any():
            codes[~finite_mask] = 1
            return (codes, np.asarray([], dtype=np.float64), 2, 1)
        return (codes, np.asarray([], dtype=np.float64), 1, None)
    sample = finite
    if sample.size > tuning_sample_size:
        rng = np.random.default_rng(random_state)
        sample = rng.choice(sample, size=tuning_sample_size, replace=False)
    quantiles = np.linspace(0.0, 1.0, requested_bins + 1)[1:-1]
    try:
        edges = np.quantile(sample, quantiles, method="linear")
    except TypeError:
        edges = np.quantile(sample, quantiles, interpolation="linear")
    edges = np.unique(edges[np.isfinite(edges)])
    codes = np.searchsorted(edges, values, side="right").astype(np.int32)
    nonmissing_bins = int(edges.size + 1)
    missing_bin = nonmissing_bins
    if (~finite_mask).any():
        codes[~finite_mask] = missing_bin
        return (codes, edges.astype(np.float64), nonmissing_bins + 1, missing_bin)
    return (codes, edges.astype(np.float64), nonmissing_bins, None)


def numeric_codes_rust(
    values: np.ndarray,
    requested_bins: int,
    *,
    tuning_sample_size: int,
    random_state: int | None,
    finite: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int | None]:
    if _native is None:
        raise RuntimeError("native extension is not installed")
    values = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if finite is None:
        finite = values[np.isfinite(values)]
    else:
        finite = np.asarray(finite, dtype=np.float64)
    sample = None
    if (
        finite.size > 0
        and requested_bins > 1
        and float(np.min(finite)) != float(np.max(finite))
        and finite.size > tuning_sample_size
    ):
        rng = np.random.default_rng(random_state)
        sample = np.ascontiguousarray(
            rng.choice(finite, size=tuning_sample_size, replace=False),
            dtype=np.float64,
        )
    codes, edges, n_bins, missing_bin = _native.numeric_bin_codes(
        values,
        int(requested_bins),
        sample,
    )
    missing = None if int(missing_bin) < 0 else int(missing_bin)
    return (
        np.asarray(codes, dtype=np.int32),
        np.asarray(edges, dtype=np.float64),
        int(n_bins),
        missing,
    )


def numeric_codes(
    values: np.ndarray,
    requested_bins: int,
    *,
    tuning_sample_size: int,
    random_state: int | None,
    finite: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int | None]:
    if _USE_RUST_NUMERIC and _native is not None:
        try:
            return numeric_codes_rust(
                values,
                requested_bins,
                tuning_sample_size=tuning_sample_size,
                random_state=random_state,
                finite=finite,
            )
        except Exception:
            pass
    return numeric_codes_reference(
        values,
        requested_bins,
        tuning_sample_size=tuning_sample_size,
        random_state=random_state,
    )


def assign_numeric_edges(
    values: np.ndarray,
    edges: np.ndarray,
    missing_bin_index: int | None,
) -> np.ndarray:
    """Assign fitted numerical edges in Rust, with NumPy as a safe fallback."""
    values = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    edges = np.ascontiguousarray(np.asarray(edges, dtype=np.float64))
    if _native is not None and hasattr(_native, "assign_numeric_edges"):
        try:
            missing = -1 if missing_bin_index is None else int(missing_bin_index)
            return np.asarray(
                _native.assign_numeric_edges(values, edges, missing),
                dtype=np.int32,
            )
        except Exception:
            pass
    codes = np.searchsorted(edges, values, side="right").astype(np.int32)
    missing = ~np.isfinite(values)
    if missing.any():
        codes[missing] = (
            -1 if missing_bin_index is None else int(missing_bin_index)
        )
    return codes
