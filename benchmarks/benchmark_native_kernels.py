#!/usr/bin/env python3
"""Compare Rust kernels with the NumPy/pandas paths they are allowed to replace.

The script reports medians. It does not turn a ratio into a universal speed claim.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

from varclus_ace import native_version
from varclus_ace._backend import _python_correlation
from varclus_ace._native_kernels import (
    categorical_codes_reference,
    categorical_codes_rust,
    numeric_codes_reference,
    numeric_codes_rust,
)


def _time(fn, repeats: int) -> dict[str, float]:
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return {
        "median_seconds": statistics.median(samples),
        "min_seconds": min(samples),
        "max_seconds": max(samples),
    }


def _ratio(reference: float, candidate: float) -> float | None:
    if candidate <= 0:
        return None
    return reference / candidate


def categorical_case(n: int, cardinality: int, seed: int, repeats: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    labels = rng.choice([f"level-{i}" for i in range(cardinality)], size=n).astype(object)
    labels[rng.random(n) < 0.03] = None
    series = pd.Series(labels)
    kwargs = dict(min_category_count=2, rare_category_fraction=0.005, max_categories=256)
    reference = categorical_codes_reference(series, **kwargs)
    candidate = categorical_codes_rust(series, **kwargs)
    codes_match = np.array_equal(reference[0], candidate[0]) and reference[1] == candidate[1]
    pandas_time = _time(lambda: categorical_codes_reference(series, **kwargs), repeats)
    rust_time = _time(lambda: categorical_codes_rust(series, **kwargs), repeats)
    return {
        "rows": n,
        "cardinality": cardinality,
        "parity": codes_match,
        "pandas": pandas_time,
        "rust": rust_time,
        "rust_vs_pandas": _ratio(pandas_time["median_seconds"], rust_time["median_seconds"]),
    }


def numeric_case(n: int, bins: int, seed: int, repeats: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=n)
    values[rng.random(n) < 0.03] = np.nan
    kwargs = dict(tuning_sample_size=50_000, random_state=seed)
    reference = numeric_codes_reference(values, bins, **kwargs)
    candidate = numeric_codes_rust(values, bins, **kwargs)
    parity = (
        np.array_equal(reference[0], candidate[0])
        and np.array_equal(reference[1], candidate[1])
        and reference[2:] == candidate[2:]
    )
    numpy_time = _time(lambda: numeric_codes_reference(values, bins, **kwargs), repeats)
    rust_time = _time(lambda: numeric_codes_rust(values, bins, **kwargs), repeats)
    return {
        "rows": n,
        "requested_bins": bins,
        "parity": parity,
        "numpy": numpy_time,
        "rust": rust_time,
        "rust_vs_numpy": _ratio(numpy_time["median_seconds"], rust_time["median_seconds"]),
    }


def gram_case(rows: int, cols: int, seed: int, repeats: int) -> dict[str, object]:
    from varclus_ace import _native

    rng = np.random.default_rng(seed)
    latent = max(2, min(8, cols))
    matrix = rng.normal(size=(rows, latent)) @ rng.normal(size=(latent, cols))
    matrix = np.ascontiguousarray(matrix + rng.normal(scale=0.05, size=(rows, cols)))
    reference = _python_correlation(matrix)
    scalar = np.asarray(_native.correlation_cpu(matrix), dtype=np.float64)
    numpy_time = _time(lambda: _python_correlation(matrix), repeats)
    scalar_time = _time(lambda: _native.correlation_cpu(matrix), repeats)
    return {
        "rows": rows,
        "columns": cols,
        "scalar_max_abs": float(np.max(np.abs(scalar - reference))),
        "parity_atol_1e_10": bool(np.allclose(scalar, reference, rtol=1e-10, atol=1e-10)),
        "numpy_blas": numpy_time,
        "rust_scalar": scalar_time,
        "rust_vs_numpy": _ratio(numpy_time["median_seconds"], scalar_time["median_seconds"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cpu = platform.processor() or platform.machine()
    payload = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cpu": cpu,
        "native_version": native_version(),
        "note": (
            "Ratios are median_reference / median_candidate on this machine. "
            "They are not a universal speedup. A matrixmultiply Gram was slower than "
            "NumPy BLAS on 500_000×20 (0.124s vs 0.070s), 100_000×80 (0.115s vs 0.048s) "
            "and 20_000×200 (0.056s vs 0.018s), so it is not shipped. Automatic "
            "correlation uses Rust only at or below 3,000 rows and 16 columns. "
            "Categorical frequency ties stay with pandas value_counts and sort_values; "
            "Rust only assigns the row codes from that mapping."
        ),
        "categorical": [
            categorical_case(200_000, 8, 1, args.repeats),
            categorical_case(200_000, 4_000, 2, args.repeats),
        ],
        "numeric_binning": [
            numeric_case(200_000, 12, 3, args.repeats),
            numeric_case(500_000, 12, 4, args.repeats),
        ],
        "gram": [
            gram_case(300, 8, 8, args.repeats),
            gram_case(3_000, 16, 9, args.repeats),
            gram_case(5_000, 24, 10, args.repeats),
            gram_case(500_000, 20, 5, args.repeats),
            gram_case(100_000, 80, 6, args.repeats),
            gram_case(20_000, 200, 7, args.repeats),
        ],
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
