"""OpenML-150 real-data validation for the native ACE preprocessing engine.

The suite is deterministic: deduplicate datasets from OpenML-CC18 (99),
New_OpenML_Suite_2025_classification (454), then AutoML Benchmark All
Classification (271) until exactly 150 unique classification datasets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import openml
from openml.tasks import TaskType
import pandas as pd
from fastbinning import NumericalBinning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import type_of_target

from varclus_ace import MixedDataEncoder, VarClusACE, __version__ as ace_version


SUITES = (
    (99, "OpenML-CC18"),
    (454, "New_OpenML_Suite_2025_classification"),
    (271, "AutoML_Benchmark_All_Classification"),
)


def collect_tasks(limit: int) -> list[dict]:
    listing = openml.tasks.list_tasks(
        task_type=TaskType.SUPERVISED_CLASSIFICATION,
        size=10_000,
    )
    if "status" in listing.columns:
        active = listing["status"].astype(str).str.lower().eq("active")
        if active.any():
            listing = listing.loc[active].copy()
    if listing.empty:
        raise RuntimeError("OpenML returned no active classification tasks.")

    task_col = "tid" if "tid" in listing.columns else "task_id"
    data_col = "did" if "did" in listing.columns else "dataset_id"
    if task_col not in listing.columns or data_col not in listing.columns:
        raise RuntimeError(
            f"Unexpected OpenML task-list columns: {list(listing.columns)}"
        )

    listing = listing.copy()
    listing[task_col] = listing[task_col].astype(int)
    listing[data_col] = listing[data_col].astype(int)

    # If multiple classification tasks exist for one dataset, prefer the
    # smallest task id for deterministic reproducibility.
    listing = listing.sort_values([data_col, task_col], kind="stable")
    preferred_task_by_dataset = (
        listing.drop_duplicates(data_col, keep="first")
        .set_index(data_col)[task_col]
        .to_dict()
    )
    dataset_by_task = (
        listing.drop_duplicates(task_col, keep="first")
        .set_index(task_col)[data_col]
        .to_dict()
    )

    selected: list[dict] = []
    seen_datasets: set[int] = set()

    for suite_id, suite_name in SUITES:
        suite = openml.study.get_suite(suite_id)
        for task_id in map(int, suite.tasks):
            dataset_id = dataset_by_task.get(task_id)
            if dataset_id is None or dataset_id in seen_datasets:
                continue
            seen_datasets.add(dataset_id)
            selected.append(
                {
                    "suite_id": int(suite_id),
                    "suite": suite_name,
                    "task_id": int(task_id),
                    "dataset_id": int(dataset_id),
                }
            )
            if len(selected) == limit:
                return selected

    # Fill any remaining slots from active OpenML classification tasks. This
    # is deterministic and only used if the curated-suite union has < limit
    # unique datasets after de-duplication.
    for dataset_id in sorted(preferred_task_by_dataset):
        dataset_id = int(dataset_id)
        if dataset_id in seen_datasets:
            continue
        selected.append(
            {
                "suite_id": 0,
                "suite": "OpenML_active_classification_fill",
                "task_id": int(preferred_task_by_dataset[dataset_id]),
                "dataset_id": dataset_id,
            }
        )
        seen_datasets.add(dataset_id)
        if len(selected) == limit:
            return selected

    raise RuntimeError(
        f"Only {len(selected)} unique active classification datasets found; "
        f"need {limit}."
    )


def stratified_cap(
    X: pd.DataFrame,
    y: np.ndarray,
    max_rows: int | None,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    if max_rows is None or len(X) <= max_rows:
        return X.reset_index(drop=True), np.asarray(y)
    indices = np.arange(len(X))
    keep, _ = train_test_split(
        indices,
        train_size=max_rows,
        random_state=seed,
        stratify=y,
    )
    keep = np.sort(keep)
    return X.iloc[keep].reset_index(drop=True), np.asarray(y)[keep]


def binary_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    auc = float(roc_auc_score(y_true, score))
    return max(auc, 1.0 - auc)


def numeric_columns(frame: pd.DataFrame) -> list:
    cols = [
        name
        for name in frame.columns
        if pd.api.types.is_numeric_dtype(frame[name].dtype)
        and not pd.api.types.is_bool_dtype(frame[name].dtype)
        and frame[name].nunique(dropna=True) > 2
    ]
    cols.sort(
        key=lambda name: int(frame[name].nunique(dropna=True)),
        reverse=True,
    )
    return cols


def stratified_subset(
    indices: np.ndarray,
    y: np.ndarray,
    size: int,
    seed: int,
) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if size >= len(indices):
        return indices
    chosen, _ = train_test_split(
        indices,
        train_size=size,
        random_state=seed,
        stratify=y[indices],
    )
    return np.sort(np.asarray(chosen, dtype=np.int64))


def compare_fastbinning_real(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    max_features: int,
    seed: int,
) -> list[dict]:
    if len(np.unique(y_train)) != 2:
        return []
    comparisons: list[dict] = []
    for name in numeric_columns(X_train)[:max_features]:
        train = pd.to_numeric(X_train[name], errors="coerce").to_numpy(
            dtype=np.float64
        )
        test = pd.to_numeric(X_test[name], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if np.isfinite(train).sum() < 20:
            continue
        if np.nanmin(train) == np.nanmax(train):
            continue

        # Match ACE's leakage-safe fit_transform semantics: five training-only
        # folds plus a final full-training fit used for the untouched OpenML
        # holdout. Runtime therefore compares equivalent work.
        splitter = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )
        started = time.perf_counter()
        for fold_train, fold_valid in splitter.split(train, y_train):
            fold_model = NumericalBinning(
                max_bins=10,
                min_bin_pct=0.01,
                max_bin_pct=0.50,
            )
            fold_model.fit(
                np.ascontiguousarray(train[fold_train], dtype=np.float64),
                np.ascontiguousarray(y_train[fold_train], dtype=np.int32),
            )
            fold_model.transform(
                np.ascontiguousarray(train[fold_valid], dtype=np.float64)
            )
        fb = NumericalBinning(
            max_bins=10,
            min_bin_pct=0.01,
            max_bin_pct=0.50,
        )
        fb.fit(
            np.ascontiguousarray(train, dtype=np.float64),
            np.ascontiguousarray(y_train, dtype=np.int32),
        )
        fast_oof_seconds = time.perf_counter() - started
        fast_test = np.asarray(
            fb.transform(np.ascontiguousarray(test, dtype=np.float64)),
            dtype=np.float64,
        )
        fast_auc = binary_auc(y_test, fast_test)

        ace = MixedDataEncoder(
            max_bins=10,
            numeric_binning="optimal",
            optimization="auto",
            cv=5,
            integer_as_categorical=False,
            n_jobs=1,
            random_state=seed,
        )
        started = time.perf_counter()
        ace.fit_transform(pd.DataFrame({name: train}), y_train)
        ace_oof_seconds = time.perf_counter() - started
        ace_test = ace.transform(pd.DataFrame({name: test}))[:, 0]
        ace_auc = binary_auc(y_test, ace_test)
        diag = ace.feature_diagnostics().iloc[0]

        comparisons.append(
            {
                "feature": str(name),
                "fast_oof_seconds": float(fast_oof_seconds),
                "ace_oof_seconds": float(ace_oof_seconds),
                "ace_vs_fast_time_ratio": float(
                    ace_oof_seconds / max(fast_oof_seconds, 1e-12)
                ),
                "fast_auc": float(fast_auc),
                "ace_auc": float(ace_auc),
                "ace_minus_fast_auc": float(ace_auc - fast_auc),
                "ace_bins": int(diag["n_bins"]),
                "ace_engine": str(diag.get("binning_engine", "")),
                "ace_trend": str(diag.get("binning_trend", "")),
            }
        )
    return comparisons


def evaluate_task(
    spec: dict,
    *,
    max_rows: int | None,
    seed: int,
    fast_features: int,
) -> dict:
    started_total = time.perf_counter()
    task = openml.tasks.get_task(
        spec["task_id"],
        download_splits=True,
        download_data=True,
        download_qualities=False,
    )
    X, y = task.get_X_and_y(dataset_format="dataframe")
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    target_kind = type_of_target(y)
    if target_kind not in {"binary", "multiclass"}:
        raise RuntimeError(f"Unexpected classification target type: {target_kind}")

    labels = LabelEncoder()
    y_encoded = labels.fit_transform(np.asarray(y)).astype(np.int32, copy=False)
    classes, class_counts = np.unique(y_encoded, return_counts=True)
    if len(classes) < 2 or int(class_counts.min()) < 4:
        raise RuntimeError("Too few observations in the least frequent class")

    train_idx, test_idx = task.get_train_test_split_indices(
        fold=0,
        repeat=0,
        sample=0,
    )
    train_idx = np.asarray(train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)

    if max_rows is not None and len(train_idx) + len(test_idx) > max_rows:
        train_share = len(train_idx) / max(len(train_idx) + len(test_idx), 1)
        train_size = max(len(classes) * 2, int(round(max_rows * train_share)))
        train_size = min(train_size, len(train_idx))
        test_size = max(len(classes) * 2, max_rows - train_size)
        test_size = min(test_size, len(test_idx))
        train_idx = stratified_subset(
            train_idx,
            y_encoded,
            train_size,
            seed,
        )
        test_idx = stratified_subset(
            test_idx,
            y_encoded,
            test_size,
            seed + 1,
        )

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y_encoded[train_idx]
    y_test = y_encoded[test_idx]

    selector = VarClusACE(
        output="encoded",
        optimization="auto",
        backend="auto",
        random_state=seed,
    )
    started = time.perf_counter()
    train_encoded = selector.fit_transform(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    test_encoded = selector.transform(X_test)
    transform_seconds = time.perf_counter() - started

    if not np.isfinite(train_encoded).all() or not np.isfinite(test_encoded).all():
        raise RuntimeError("ACE produced non-finite encoded values")
    if train_encoded.shape[1] == 0:
        raise RuntimeError("ACE selected zero output columns")

    model = LogisticRegression(max_iter=500, random_state=seed)
    started = time.perf_counter()
    model.fit(train_encoded, y_train)
    model_seconds = time.perf_counter() - started
    prediction = model.predict(test_encoded)
    balanced_accuracy = float(balanced_accuracy_score(y_test, prediction))

    auc = None
    if len(classes) == 2:
        probability = model.predict_proba(test_encoded)[:, 1]
        auc = float(roc_auc_score(y_test, probability))

    comparisons = compare_fastbinning_real(
        X_train,
        X_test,
        y_train,
        y_test,
        max_features=fast_features,
        seed=seed,
    )

    diagnostics = selector.feature_diagnostics()
    native_optimal = int(
        (diagnostics.get("binning_engine", pd.Series(dtype=str)) == "rust_native_oof").sum()
    )
    native_codes = int(
        (diagnostics.get("encoding_engine", pd.Series(dtype=str)) == "rust_native_codes").sum()
    )

    ratios = [row["ace_vs_fast_time_ratio"] for row in comparisons]
    auc_deltas = [row["ace_minus_fast_auc"] for row in comparisons]
    cells = max(len(X_train) * max(X_train.shape[1], 1), 1)

    return {
        **spec,
        "dataset_name": str(task.get_dataset().name),
        "status": "ok",
        "target_type": target_kind,
        "rows": int(len(X)),
        "evaluated_rows": int(len(X_train) + len(X_test)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "split": "OpenML task repeat=0 fold=0 sample=0",
        "columns": int(X.shape[1]),
        "classes": int(len(classes)),
        "fit_seconds": float(fit_seconds),
        "transform_seconds": float(transform_seconds),
        "model_seconds": float(model_seconds),
        "seconds_per_million_input_cells": float(fit_seconds * 1_000_000 / cells),
        "selected_original_features": int(selector.get_support(indices=True).size),
        "selected_encoded_features": int(train_encoded.shape[1]),
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": auc,
        "native_optimal_features": native_optimal,
        "native_code_features": native_codes,
        "fastbinning_features_compared": int(len(comparisons)),
        "median_ace_vs_fast_time_ratio": (
            float(np.median(ratios)) if ratios else None
        ),
        "median_ace_minus_fast_auc": (
            float(np.median(auc_deltas)) if auc_deltas else None
        ),
        "fastbinning_comparisons": comparisons,
        "total_seconds": float(time.perf_counter() - started_total),
    }


def summarize(rows: list[dict]) -> dict:
    ok = [row for row in rows if row.get("status") == "ok"]
    failed = [row for row in rows if row.get("status") != "ok"]
    ratios = [
        row["median_ace_vs_fast_time_ratio"]
        for row in ok
        if row.get("median_ace_vs_fast_time_ratio") is not None
    ]
    auc_deltas = [
        row["median_ace_minus_fast_auc"]
        for row in ok
        if row.get("median_ace_minus_fast_auc") is not None
    ]
    return {
        "datasets": len(rows),
        "successes": len(ok),
        "failures": len(failed),
        "success_rate": float(len(ok) / max(len(rows), 1)),
        "median_fit_seconds": (
            float(np.median([row["fit_seconds"] for row in ok])) if ok else None
        ),
        "median_seconds_per_million_input_cells": (
            float(
                np.median(
                    [row["seconds_per_million_input_cells"] for row in ok]
                )
            )
            if ok
            else None
        ),
        "median_balanced_accuracy": (
            float(np.median([row["balanced_accuracy"] for row in ok])) if ok else None
        ),
        "binary_numeric_datasets_compared": len(ratios),
        "median_ace_vs_fast_time_ratio": (
            float(np.median(ratios)) if ratios else None
        ),
        "median_ace_minus_fast_auc": (
            float(np.median(auc_deltas)) if auc_deltas else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--fast-features", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/openml150"))
    args = parser.parse_args()

    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")

    openml.config.cache_directory = os.environ.get(
        "OPENML_CACHE_DIR",
        str(Path.home() / ".cache" / "openml"),
    )
    if args.manifest is not None:
        payload = json.loads(args.manifest.read_text(encoding="utf-8"))
        all_tasks = list(payload["datasets"])
        if len(all_tasks) != args.limit:
            raise RuntimeError(
                f"Manifest contains {len(all_tasks)} datasets; expected {args.limit}."
            )
    else:
        all_tasks = collect_tasks(args.limit)
    tasks = [
        spec
        for index, spec in enumerate(all_tasks)
        if index % args.shard_count == args.shard_index
    ]

    rows: list[dict] = []
    for number, spec in enumerate(tasks, start=1):
        print(
            f"[{number}/{len(tasks)}] task={spec['task_id']} "
            f"dataset={spec['dataset_id']} suite={spec['suite']}",
            flush=True,
        )
        try:
            row = evaluate_task(
                spec,
                max_rows=args.max_rows,
                seed=args.seed,
                fast_features=args.fast_features,
            )
        except Exception as error:
            row = {
                **spec,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)

    result = {
        "environment": {
            "ace_version": ace_version,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
        },
        "selection": {
            "suite_order": [suite_id for suite_id, _ in SUITES],
            "manifest": None if args.manifest is None else str(args.manifest),
            "unique_datasets_requested": args.limit,
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "max_rows": args.max_rows,
            "fast_features": args.fast_features,
        },
        "summary": summarize(rows),
        "results": rows,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"openml150_shard_{args.shard_index:02d}.json"
    output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(
        [{k: v for k, v in row.items() if k != "fastbinning_comparisons"} for row in rows]
    ).to_csv(output.with_suffix(".csv"), index=False)
    print(f"RESULT={output}")
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
