from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

from varclus_ace import MixedDataEncoder


DEFAULT_DATASET_ID = 42477


def _encode_binary_target(y: pd.Series) -> tuple[np.ndarray, list[str]]:
    values = y.astype("string").fillna("__MISSING_TARGET__")
    classes, encoded = np.unique(values.to_numpy(), return_inverse=True)
    if len(classes) != 2:
        raise ValueError(f"Expected a binary target; got {len(classes)} classes.")
    return encoded.astype(np.int8, copy=False), [str(value) for value in classes]


def _load_dataset(dataset_id: int) -> tuple[pd.DataFrame, np.ndarray, dict]:
    bunch = fetch_openml(data_id=int(dataset_id), as_frame=True, parser="auto")
    X = pd.DataFrame(bunch.data).reset_index(drop=True)
    y, classes = _encode_binary_target(pd.Series(bunch.target).reset_index(drop=True))
    numeric = []
    for column in X.columns:
        converted = pd.to_numeric(X[column], errors="coerce")
        finite = np.isfinite(converted.to_numpy(dtype=np.float64))
        if finite.mean() >= 0.95 and converted.nunique(dropna=True) >= 8:
            X[column] = converted
            numeric.append(column)
    if len(numeric) < 5:
        raise ValueError(f"Dataset has only {len(numeric)} usable numeric variables.")
    details = getattr(bunch, "details", None) or {}
    return X.loc[:, numeric], y, {
        "dataset_id": int(dataset_id),
        "dataset_name": str(details.get("name", "OpenML")),
        "rows": int(len(X)),
        "numeric_features": int(len(numeric)),
        "target_classes": classes,
    }


def _fit_encoder(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    method: str,
    optimization: str,
    n_jobs: int,
) -> tuple[MixedDataEncoder, pd.DataFrame, float]:
    encoder = MixedDataEncoder(
        numeric_binning=method,
        optimization=optimization,
        integer_as_categorical=False,
        n_jobs=n_jobs,
        random_state=42,
    )
    started = time.perf_counter()
    encoder.fit_transform(X, y)
    seconds = time.perf_counter() - started
    diagnostics = encoder.feature_diagnostics().copy()
    diagnostics["method"] = method
    diagnostics["fit_transform_seconds_total"] = float(seconds)
    return encoder, diagnostics, float(seconds)


def _comparison(
    legacy: pd.DataFrame,
    optimal: pd.DataFrame,
) -> pd.DataFrame:
    left = legacy.add_prefix("legacy_").rename(columns={"legacy_feature": "feature"})
    right = optimal.add_prefix("optimal_").rename(columns={"optimal_feature": "feature"})
    frame = left.merge(right, on="feature", how="inner")
    frame["delta_oof_gain"] = (
        pd.to_numeric(frame["optimal_oof_predictive_gain"], errors="coerce")
        - pd.to_numeric(frame["legacy_oof_predictive_gain"], errors="coerce")
    )
    frame["delta_oof_loss"] = (
        pd.to_numeric(frame["optimal_oof_loss"], errors="coerce")
        - pd.to_numeric(frame["legacy_oof_loss"], errors="coerce")
    )
    frame["delta_information_value"] = (
        pd.to_numeric(frame["optimal_information_value"], errors="coerce")
        - pd.to_numeric(frame["legacy_information_value"], errors="coerce")
    )
    frame["bin_reduction_vs_prebins"] = 1.0 - (
        pd.to_numeric(frame["optimal_n_bins"], errors="coerce")
        / pd.to_numeric(frame["optimal_prebins"], errors="coerce")
    )
    return frame


def _raw_examples(
    X: pd.DataFrame,
    encoder: MixedDataEncoder,
    features: list[str],
) -> pd.DataFrame:
    states = {str(state.name): state for state in encoder.feature_states_}
    rows = []
    quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]
    for feature in features:
        state = states[feature]
        values = pd.to_numeric(X[feature], errors="coerce").to_numpy(dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        raw_points = np.quantile(finite, quantiles)
        edges = np.asarray(state.edges, dtype=np.float64)
        encoding = np.asarray(state.full_encoding, dtype=np.float64)
        for quantile, raw in zip(quantiles, raw_points, strict=True):
            code = int(np.searchsorted(edges, raw, side="right"))
            lower = float("-inf") if code == 0 else float(edges[code - 1])
            upper = float("inf") if code == len(edges) else float(edges[code])
            rows.append(
                {
                    "feature": feature,
                    "raw_quantile": float(quantile),
                    "raw_value": float(raw),
                    "optimal_bin": code,
                    "interval": f"[{lower:.6g}, {upper:.6g})",
                    "woe": float(encoding[code]),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare quantile WOE with ACE OOF optimal numeric binning."
    )
    parser.add_argument("--dataset-id", type=int, default=DEFAULT_DATASET_ID)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument(
        "--optimization",
        choices=["fast", "balanced", "thorough"],
        default="balanced",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    X, y, info = _load_dataset(args.dataset_id)
    if args.max_rows is not None and len(X) > args.max_rows:
        rng = np.random.default_rng(42)
        rows = np.sort(rng.choice(len(X), size=int(args.max_rows), replace=False))
        X = X.iloc[rows].reset_index(drop=True)
        y = y[rows]
        info["rows"] = int(len(X))

    threads = int(os.environ.get("ACE_BENCH_THREADS", os.cpu_count() or 1))
    legacy, legacy_diag, legacy_seconds = _fit_encoder(
        X,
        y,
        method="quantile",
        optimization=args.optimization,
        n_jobs=threads,
    )
    optimal, optimal_diag, optimal_seconds = _fit_encoder(
        X,
        y,
        method="optimal",
        optimization=args.optimization,
        n_jobs=threads,
    )

    comparison = _comparison(legacy_diag, optimal_diag)
    top = (
        comparison.sort_values(
            ["optimal_oof_predictive_gain", "delta_oof_gain"],
            ascending=[False, False],
        )
        .head(int(args.top))
        .copy()
    )
    top_features = top["feature"].astype(str).tolist()

    bin_tables = []
    for feature in top_features:
        table = optimal.binning_table(X, y, feature)
        bin_tables.append(table)
    top_bins = pd.concat(bin_tables, ignore_index=True) if bin_tables else pd.DataFrame()
    raw_examples = _raw_examples(X, optimal, top_features)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or (
        Path(__file__).parent / "results" / f"optimal_binning_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(output_dir / "comparison.csv", index=False)
    top.to_csv(output_dir / "top5_variable_overview.csv", index=False)
    top_bins.to_csv(output_dir / "top5_bins.csv", index=False)
    raw_examples.to_csv(output_dir / "top5_raw_to_woe.csv", index=False)

    summary = {
        **info,
        "threads": threads,
        "optimization": args.optimization,
        "legacy_seconds": legacy_seconds,
        "optimal_seconds": optimal_seconds,
        "runtime_ratio_optimal_vs_quantile": optimal_seconds / max(legacy_seconds, 1e-12),
        "median_legacy_oof_gain": float(
            pd.to_numeric(legacy_diag["oof_predictive_gain"], errors="coerce").median()
        ),
        "median_optimal_oof_gain": float(
            pd.to_numeric(optimal_diag["oof_predictive_gain"], errors="coerce").median()
        ),
        "median_delta_oof_gain": float(
            pd.to_numeric(comparison["delta_oof_gain"], errors="coerce").median()
        ),
        "top_features": top_features,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n=== Optimal binning benchmark ===")
    print(json.dumps(summary, indent=2, default=str))
    print("\n=== Top 5 variables ===")
    columns = [
        "feature",
        "legacy_n_bins",
        "optimal_prebins",
        "optimal_n_bins",
        "optimal_merge_steps",
        "legacy_oof_predictive_gain",
        "optimal_oof_predictive_gain",
        "delta_oof_gain",
        "optimal_information_value",
    ]
    print(top.loc[:, [c for c in columns if c in top.columns]].to_string(index=False))

    for feature in top_features:
        print(f"\n--- {feature}: RAW -> optimal bins -> WOE ---")
        print(
            top_bins.loc[top_bins["feature"] == feature,
                         ["interval", "count", "events", "event_rate", "encoded_value"]]
            .to_string(index=False)
        )
        print("\nRaw representative values:")
        print(
            raw_examples.loc[raw_examples["feature"] == feature,
                             ["raw_quantile", "raw_value", "interval", "woe"]]
            .to_string(index=False)
        )

    print(f"\nResults: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
