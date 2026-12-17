"""Head-to-head numerical-binning benchmark: ACE vs hanacardData/fastbinning."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time

import numpy as np
import pandas as pd
from fastbinning import NumericalBinning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from varclus_ace import MixedDataEncoder, __version__ as ace_version


def make_data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=n).astype(np.float64, copy=False)
    prob = 1.0 / (1.0 + np.exp(-(x * 2.0)))
    y = (rng.random(n) < prob).astype(np.int32)
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def oriented_auc(y: np.ndarray, score: np.ndarray) -> float:
    auc = float(roc_auc_score(y, score))
    return max(auc, 1.0 - auc)


def is_monotonic(values: list[float], tol: float = 1e-12) -> bool:
    if len(values) <= 2:
        return True
    inc = all(values[i + 1] + tol >= values[i] for i in range(len(values) - 1))
    dec = all(values[i + 1] <= values[i] + tol for i in range(len(values) - 1))
    return bool(inc or dec)


def fast_single_fit(x: np.ndarray, y: np.ndarray, repeats: int) -> dict:
    times: list[float] = []
    bins = None
    for _ in range(repeats):
        model = NumericalBinning(max_bins=10, min_bin_pct=0.05, max_bin_pct=0.15)
        started = time.perf_counter()
        bins = model.fit(x, y)
        times.append(time.perf_counter() - started)
    assert bins is not None
    event_rates = [float(b.event_rate) for b in bins if not b.is_missing]
    return {
        "median_seconds": float(statistics.median(times)),
        "min_seconds": float(min(times)),
        "times_seconds": [float(v) for v in times],
        "iv": float(sum(float(b.iv) for b in bins)),
        "n_bins": int(sum(not b.is_missing for b in bins)),
        "monotonic_event_rate": is_monotonic(event_rates),
    }


def fast_oof(x: np.ndarray, y: np.ndarray, folds: int, seed: int) -> dict:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.empty(x.shape[0], dtype=np.float64)
    started = time.perf_counter()
    for train_idx, valid_idx in splitter.split(x, y):
        model = NumericalBinning(max_bins=10, min_bin_pct=0.05, max_bin_pct=0.15)
        model.fit(
            np.ascontiguousarray(x[train_idx], dtype=np.float64),
            np.ascontiguousarray(y[train_idx], dtype=np.int32),
        )
        oof[valid_idx] = np.asarray(
            model.transform(np.ascontiguousarray(x[valid_idx], dtype=np.float64)),
            dtype=np.float64,
        )
    seconds = time.perf_counter() - started
    auc = oriented_auc(y, oof)
    return {
        "seconds": float(seconds),
        "oof_auc": auc,
        "oof_gini": float(2.0 * auc - 1.0),
    }


def ace_fit(x: np.ndarray, y: np.ndarray, repeats: int, folds: int, seed: int) -> dict:
    frame = pd.DataFrame({"x": x}, copy=False)
    times: list[float] = []
    encoder = None
    encoded = None
    for _ in range(repeats):
        encoder = MixedDataEncoder(
            numeric_binning="optimal",
            optimization="balanced",
            cv=folds,
            integer_as_categorical=False,
            n_jobs=1,
            random_state=seed,
        )
        started = time.perf_counter()
        encoded = encoder.fit_transform(frame, y)
        times.append(time.perf_counter() - started)
    assert encoder is not None and encoded is not None
    diag = encoder.feature_diagnostics().iloc[0]
    table = encoder.binning_table(frame, y, "x")
    rates = [
        float(v)
        for interval, v in zip(table["interval"], table["event_rate"], strict=True)
        if str(interval) != "MISSING"
    ]
    auc = oriented_auc(y, np.asarray(encoded[:, 0], dtype=np.float64))
    return {
        "median_seconds": float(statistics.median(times)),
        "min_seconds": float(min(times)),
        "times_seconds": [float(v) for v in times],
        "iv": float(diag.get("information_value", np.nan)),
        "n_bins": int(diag["n_bins"]),
        "binning_method": str(diag.get("binning_method", "")),
        "optimal_screened": bool(diag.get("optimal_screened", False)),
        "oof_auc": auc,
        "oof_gini": float(2.0 * auc - 1.0),
        "monotonic_event_rate": is_monotonic(rates),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    x, y = make_data(args.rows, args.seed)
    fast_direct = fast_single_fit(x, y, args.repeats)
    fast_cv = fast_oof(x, y, args.folds, args.seed)
    ace = ace_fit(x, y, args.repeats, args.folds, args.seed)

    result = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "ace_version": ace_version,
        },
        "data": {
            "rows": int(args.rows),
            "event_rate": float(y.mean()),
            "generator": "fastbinning README benchmark: x~N(0,1), p=sigmoid(2x)",
            "folds": int(args.folds),
            "repeats": int(args.repeats),
        },
        "fastbinning_direct": fast_direct,
        "fastbinning_cross_fitted": fast_cv,
        "ace_cross_fitted": ace,
    }
    result["comparison"] = {
        "ace_vs_fast_direct_time_ratio": float(
            ace["median_seconds"] / max(fast_direct["median_seconds"], 1e-12)
        ),
        "ace_vs_fast_crossfit_time_ratio": float(
            ace["median_seconds"] / max(fast_cv["seconds"], 1e-12)
        ),
        "ace_minus_fast_oof_auc": float(ace["oof_auc"] - fast_cv["oof_auc"]),
        "ace_minus_fast_iv": float(ace["iv"] - fast_direct["iv"]),
    }

    print(json.dumps(result, indent=2, sort_keys=True))
    print("RESULT_JSON=" + json.dumps(result, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
