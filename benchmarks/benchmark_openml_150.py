"""Real-data validation of ACE native optimal binning against fastbinning.

The suite is deterministic:
1. take binary datasets from OpenML-CC18 first;
2. supplement with active OpenML binary-classification datasets that satisfy
   practical quality/size constraints until 150 unique datasets are selected;
3. freeze the exact IDs in the emitted JSON/CSV result.

No synthetic data generator is used.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import openml
import pandas as pd
import truststore
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from varclus_ace import MixedDataEncoder, __version__ as ace_version

truststore.inject_into_ssl()

CC18_SUITE_ID = 99
DEFAULT_TARGET_DATASETS = 150
EXCLUDE_NAME = re.compile(
    r"(synthetic|artificial|friedman|checkerboard|random|generator|xor|parity|waveform|banana)",
    re.IGNORECASE,
)


def oriented_auc(y: np.ndarray, score: np.ndarray) -> float:
    auc = float(roc_auc_score(y, score))
    return max(auc, 1.0 - auc)


def _metadata_frame() -> pd.DataFrame:
    try:
        raw = openml.datasets.list_datasets(status="active")
    except TypeError:
        raw = openml.datasets.list_datasets(
            output_format="dataframe",
            status="active",
        )
    if isinstance(raw, pd.DataFrame):
        frame = raw.copy()
    elif isinstance(raw, dict):
        frame = pd.DataFrame.from_dict(raw, orient="index")
        if "did" not in frame.columns and "data_id" not in frame.columns:
            frame["did"] = frame.index
    else:
        frame = pd.DataFrame(raw)
    return frame.reset_index(drop=True)


def _eligible_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    def numeric(name: str, default=np.nan):
        if name not in frame.columns:
            return pd.Series(default, index=frame.index, dtype=float)
        return pd.to_numeric(frame[name], errors="coerce")

    rows = numeric("NumberOfInstances")
    features = numeric("NumberOfFeatures")
    classes = numeric("NumberOfClasses")
    minority = numeric("MinorityClassSize")
    majority = numeric("MajorityClassSize")
    names = frame.get("name", pd.Series("", index=frame.index)).astype(str)

    mask = (
        rows.between(500, 300_000, inclusive="both")
        & features.between(2, 2_000, inclusive="both")
        & classes.eq(2)
        & (minority.isna() | minority.ge(20))
        & (majority.isna() | majority.ge(20))
        & ~names.str.contains(EXCLUDE_NAME, regex=True, na=False)
    )
    eligible = frame.loc[mask].copy()
    did_col = "did" if "did" in eligible.columns else "data_id"
    eligible[did_col] = pd.to_numeric(eligible[did_col], errors="coerce")
    eligible = eligible.dropna(subset=[did_col])
    eligible[did_col] = eligible[did_col].astype(int)
    return eligible.sort_values(did_col)


def _cc18_binary_ids() -> list[int]:
    suite = openml.study.get_suite(CC18_SUITE_ID)
    raw_ids = getattr(suite, "data", None)
    if not raw_ids:
        raw_ids = getattr(suite, "data_ids", None)
    if not raw_ids:
        raw_ids = []
        for task_id in getattr(suite, "tasks", []) or []:
            try:
                task = openml.tasks.get_task(
                    int(task_id),
                    download_data=False,
                    download_splits=False,
                )
                dataset_id = getattr(task, "dataset_id", None)
                if dataset_id is not None:
                    raw_ids.append(int(dataset_id))
            except Exception:
                continue

    ids: list[int] = []
    for dataset_id in raw_ids:
        try:
            dataset = openml.datasets.get_dataset(
                int(dataset_id),
                download_data=False,
                download_qualities=True,
            )
            classes = dataset.qualities.get("NumberOfClasses")
            if classes is not None and int(classes) == 2:
                ids.append(int(dataset_id))
        except Exception:
            continue
    return ids


def discover_suite(target_count: int) -> list[int]:
    eligible = _eligible_metadata(_metadata_frame())
    did_col = "did" if "did" in eligible.columns else "data_id"
    eligible_ids = set(int(value) for value in eligible[did_col].tolist())

    selected: list[int] = []
    for dataset_id in _cc18_binary_ids():
        if dataset_id in eligible_ids and dataset_id not in selected:
            selected.append(dataset_id)

    for dataset_id in eligible[did_col].tolist():
        dataset_id = int(dataset_id)
        if dataset_id not in selected:
            selected.append(dataset_id)
        if len(selected) >= target_count:
            break

    if len(selected) < target_count:
        raise RuntimeError(
            f"Only {len(selected)} eligible binary OpenML datasets were discovered; "
            f"{target_count} requested."
        )
    return selected[:target_count]


def load_dataset(dataset_id: int) -> tuple[pd.DataFrame, np.ndarray, dict]:
    dataset = openml.datasets.get_dataset(
        int(dataset_id),
        download_data=True,
        download_qualities=False,
    )
    target = dataset.default_target_attribute
    if not target:
        raise ValueError("dataset has no default target")

    X, y_raw, _, _ = dataset.get_data(target=str(target))
    X = pd.DataFrame(X).reset_index(drop=True)
    y_raw = pd.Series(y_raw).reset_index(drop=True)
    valid = ~y_raw.isna()
    X = X.loc[valid].reset_index(drop=True)
    y_raw = y_raw.loc[valid].reset_index(drop=True)

    classes, y = np.unique(
        y_raw.astype("string").to_numpy(),
        return_inverse=True,
    )
    if len(classes) != 2:
        raise ValueError(f"expected binary target, found {len(classes)} classes")
    y = y.astype(np.int8, copy=False)

    numeric: dict[str, pd.Series] = {}
    for column in X.columns:
        converted = pd.to_numeric(X[column], errors="coerce")
        raw = converted.to_numpy(dtype=np.float64)
        finite = np.isfinite(raw)
        if finite.mean() >= 0.80:
            normalized = converted.mask(~finite, np.nan)
            if normalized.nunique(dropna=True) >= 8:
                numeric[str(column)] = normalized

    if len(numeric) < 2:
        raise ValueError("fewer than two usable numeric features")

    numeric_frame = pd.DataFrame(numeric)
    # Benchmark at most eight high-cardinality variables per dataset so the
    # 150-dataset suite remains practical while still stressing real binning.
    ranked = sorted(
        numeric_frame.columns,
        key=lambda name: int(numeric_frame[name].nunique(dropna=True)),
        reverse=True,
    )[:8]
    numeric_frame = numeric_frame.loc[:, ranked]

    return numeric_frame, y, {
        "dataset_id": int(dataset_id),
        "dataset_name": str(dataset.name),
        "rows": int(len(numeric_frame)),
        "numeric_features_tested": int(len(ranked)),
        "target_classes": [str(value) for value in classes],
    }


def fastbinning_oof(
    values: np.ndarray,
    y: np.ndarray,
    fold_ids: np.ndarray,
) -> tuple[np.ndarray, float]:
    from fastbinning import NumericalBinning

    oof = np.empty(len(y), dtype=np.float64)
    started = time.perf_counter()
    for fold in range(int(fold_ids.max()) + 1):
        train = fold_ids != fold
        valid = ~train
        model = NumericalBinning(
            max_bins=8,
            min_bin_pct=0.01,
            max_bin_pct=0.95,
        )
        model.fit(
            np.ascontiguousarray(values[train], dtype=np.float64),
            np.ascontiguousarray(y[train], dtype=np.int32),
        )
        oof[valid] = np.asarray(
            model.transform(
                np.ascontiguousarray(values[valid], dtype=np.float64)
            ),
            dtype=np.float64,
        )
    return oof, time.perf_counter() - started


def make_folds(y: np.ndarray, seed: int) -> np.ndarray:
    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )
    fold_ids = np.empty(len(y), dtype=np.int32)
    for fold, (_, valid) in enumerate(splitter.split(np.zeros(len(y)), y)):
        fold_ids[valid] = fold
    return fold_ids



def stratified_subsample_indices(y: np.ndarray, size: int, seed: int) -> np.ndarray:
    if size >= len(y):
        return np.arange(len(y), dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    raw = size * counts.astype(np.float64) / float(len(y))
    take = np.minimum(np.floor(raw).astype(np.int64), counts)
    # Guarantee representation of every class when the budget allows it.
    if size >= len(classes):
        take = np.maximum(take, 1)
    while int(take.sum()) > size:
        removable = np.flatnonzero(take > 1)
        if removable.size == 0:
            break
        idx = int(removable[np.argmax(take[removable] - raw[removable])])
        take[idx] -= 1
    remainder = int(size - take.sum())
    if remainder > 0:
        order = np.argsort(-(raw - take))
        for class_index in order:
            if remainder <= 0:
                break
            available = int(counts[class_index] - take[class_index])
            if available <= 0:
                continue
            add = min(available, remainder)
            take[class_index] += add
            remainder -= add
    pieces = []
    for class_index, n_take in enumerate(take):
        candidates = np.flatnonzero(inverse == class_index)
        pieces.append(rng.choice(candidates, size=int(n_take), replace=False))
    return np.sort(np.concatenate(pieces)).astype(np.int64)

def benchmark_dataset(dataset_id: int, max_rows: int, seed: int) -> dict:
    X, y, info = load_dataset(dataset_id)
    if len(X) > max_rows:
        selected = stratified_subsample_indices(y, max_rows, seed)
        X = X.iloc[selected].reset_index(drop=True)
        y = y[selected]
        info["rows"] = int(len(X))
        info["subsampled"] = True
    else:
        info["subsampled"] = False

    fold_ids = make_folds(y, seed)

    ace = MixedDataEncoder(
        numeric_binning="optimal",
        optimization="balanced",
        integer_as_categorical=False,
        cv=5,
        n_jobs=1,
        random_state=seed,
    )
    started = time.perf_counter()
    ace_oof = ace.fit_transform(X, y)
    ace_seconds = time.perf_counter() - started
    diagnostics = ace.feature_diagnostics().set_index("feature")

    feature_rows = []
    fast_total_seconds = 0.0
    for index, feature in enumerate(X.columns):
        values = np.ascontiguousarray(
            pd.to_numeric(X[feature], errors="coerce").to_numpy(dtype=np.float64)
        )
        fast_oof, fast_seconds = fastbinning_oof(values, y, fold_ids)
        fast_total_seconds += fast_seconds
        ace_auc = oriented_auc(y, np.asarray(ace_oof[:, index], dtype=np.float64))
        fast_auc = oriented_auc(y, fast_oof)
        row = diagnostics.loc[str(feature)]
        feature_rows.append(
            {
                "feature": str(feature),
                "ace_oof_auc": ace_auc,
                "fast_oof_auc": fast_auc,
                "delta_auc": ace_auc - fast_auc,
                "ace_iv": float(row.get("information_value", np.nan)),
                "ace_bins": int(row["n_bins"]),
                "ace_native": bool(row.get("native_optimal_binning", False)),
                "ace_monotonic": bool(row.get("monotonic", False)),
                "ace_guardrails_relaxed": bool(
                    row.get("guardrails_relaxed", False)
                ),
            }
        )

    per_feature = pd.DataFrame(feature_rows)
    return {
        **info,
        "status": "ok",
        "ace_seconds": float(ace_seconds),
        "fastbinning_5fold_seconds": float(fast_total_seconds),
        "runtime_ratio_ace_vs_fast": float(
            ace_seconds / max(fast_total_seconds, 1e-12)
        ),
        "median_delta_auc": float(per_feature["delta_auc"].median()),
        "mean_delta_auc": float(per_feature["delta_auc"].mean()),
        "worst_delta_auc": float(per_feature["delta_auc"].min()),
        "native_share": float(per_feature["ace_native"].mean()),
        "monotonic_share": float(per_feature["ace_monotonic"].mean()),
        "guardrails_relaxed_share": float(
            per_feature["ace_guardrails_relaxed"].mean()
        ),
        "features": feature_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-count", type=int, default=DEFAULT_TARGET_DATASETS)
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--suite-json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.suite_json and args.suite_json.exists():
        suite_ids = [int(value) for value in json.loads(args.suite_json.read_text())]
    else:
        suite_ids = discover_suite(args.target_count)

    shard_ids = [
        dataset_id
        for position, dataset_id in enumerate(suite_ids)
        if position % args.shard_count == args.shard_index
    ]

    results = []
    for position, dataset_id in enumerate(shard_ids, start=1):
        print(
            f"[{position}/{len(shard_ids)}] OpenML {dataset_id}",
            flush=True,
        )
        try:
            results.append(
                benchmark_dataset(dataset_id, args.max_rows, args.seed)
            )
        except Exception as error:
            results.append(
                {
                    "dataset_id": int(dataset_id),
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            )

    ok = [row for row in results if row.get("status") == "ok"]
    summary = {
        "ace_version": ace_version,
        "target_dataset_count": int(args.target_count),
        "suite_ids": suite_ids,
        "shard_index": int(args.shard_index),
        "shard_count": int(args.shard_count),
        "datasets_in_shard": len(shard_ids),
        "datasets_ok": len(ok),
        "datasets_error": len(results) - len(ok),
        "median_runtime_ratio_ace_vs_fast": (
            float(np.median([row["runtime_ratio_ace_vs_fast"] for row in ok]))
            if ok else None
        ),
        "median_dataset_delta_auc": (
            float(np.median([row["median_delta_auc"] for row in ok]))
            if ok else None
        ),
        "share_datasets_ace_not_worse_002_auc": (
            float(np.mean([row["median_delta_auc"] >= -0.002 for row in ok]))
            if ok else None
        ),
        "share_datasets_ace_at_least_as_fast": (
            float(np.mean([row["runtime_ratio_ace_vs_fast"] <= 1.0 for row in ok]))
            if ok else None
        ),
        "native_share": (
            float(np.mean([row["native_share"] for row in ok]))
            if ok else None
        ),
        "results": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
