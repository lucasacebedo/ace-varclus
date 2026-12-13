"""Build a deterministic, resource-bounded 150-dataset OpenML manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import openml
import pandas as pd
from openml.tasks import TaskType

SUITES = (
    (99, "OpenML-CC18"),
    (454, "New_OpenML_Suite_2025_classification"),
    (271, "AutoML_Benchmark_All_Classification"),
)


def _find_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    normalized = {str(column).lower(): str(column) for column in frame.columns}
    for candidate in candidates:
        match = normalized.get(candidate.lower())
        if match is not None:
            return match
    return None


def _finite_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _balance_for_modulo(tasks: list[dict], shard_count: int) -> list[dict]:
    """Order tasks so index modulo shard_count has balanced raw-cell load.

    This is longest-processing-time greedy assignment using only OpenML size
    metadata. It does not inspect ACE runtime, quality, failures, or accuracy.
    """
    if shard_count <= 1:
        return list(tasks)
    buckets: list[list[dict]] = [[] for _ in range(shard_count)]
    loads = [0 for _ in range(shard_count)]
    ordered = sorted(
        tasks,
        key=lambda task: (
            -int(task["manifest_raw_cells"]),
            int(task["dataset_id"]),
            int(task["task_id"]),
        ),
    )
    for task in ordered:
        shard = min(range(shard_count), key=lambda index: (loads[index], index))
        buckets[shard].append(task)
        loads[shard] += int(task["manifest_raw_cells"])

    # The benchmark selects index % shard_count, so interleave the buckets.
    output: list[dict] = []
    depth = max(len(bucket) for bucket in buckets)
    for position in range(depth):
        for bucket in buckets:
            if position < len(bucket):
                output.append(bucket[position])
    return output


def collect_tasks(
    limit: int,
    *,
    min_instances: int,
    max_instances: int,
    max_features: int,
    max_raw_cells: int,
    min_minority_class: int,
) -> list[dict]:
    listing = openml.tasks.list_tasks(
        task_type=TaskType.SUPERVISED_CLASSIFICATION,
        size=10_000,
        output_format="dataframe",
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

    instances_col = _find_column(
        listing,
        ("NumberOfInstances", "number_instances", "n_instances"),
    )
    features_col = _find_column(
        listing,
        ("NumberOfFeatures", "number_features", "n_features"),
    )
    minority_col = _find_column(
        listing,
        ("MinorityClassSize", "minority_class_size"),
    )
    if instances_col is None or features_col is None:
        raise RuntimeError(
            "OpenML task listing did not include NumberOfInstances and "
            "NumberOfFeatures, which are required for a memory-bounded suite."
        )

    listing = listing.copy()
    listing[task_col] = listing[task_col].astype(int)
    listing[data_col] = listing[data_col].astype(int)

    eligible_rows: list[dict] = []
    rejected = {
        "missing_size": 0,
        "too_small": 0,
        "too_many_rows": 0,
        "too_many_features": 0,
        "too_many_cells": 0,
        "rare_class": 0,
    }
    for record in listing.to_dict(orient="records"):
        instances = _finite_number(record.get(instances_col))
        features = _finite_number(record.get(features_col))
        minority = (
            _finite_number(record.get(minority_col))
            if minority_col is not None
            else None
        )
        if instances is None or features is None:
            rejected["missing_size"] += 1
            continue
        instances_i = int(instances)
        features_i = int(features)
        raw_cells = instances_i * max(features_i, 1)
        if instances_i < min_instances:
            rejected["too_small"] += 1
            continue
        if instances_i > max_instances:
            rejected["too_many_rows"] += 1
            continue
        if features_i > max_features:
            rejected["too_many_features"] += 1
            continue
        if raw_cells > max_raw_cells:
            rejected["too_many_cells"] += 1
            continue
        if minority is not None and minority < min_minority_class:
            rejected["rare_class"] += 1
            continue
        eligible_rows.append(
            {
                **record,
                "_instances": instances_i,
                "_features": features_i,
                "_raw_cells": raw_cells,
                "_minority": None if minority is None else int(minority),
            }
        )

    eligible = pd.DataFrame(eligible_rows)
    if eligible.empty:
        raise RuntimeError(
            f"No classification tasks satisfy the resource limits: {rejected}"
        )

    eligible = eligible.sort_values([data_col, task_col], kind="stable")
    preferred = eligible.drop_duplicates(data_col, keep="first")
    preferred_by_dataset = {
        int(row[data_col]): row
        for row in preferred.to_dict(orient="records")
    }
    row_by_task = {
        int(row[task_col]): row
        for row in eligible.drop_duplicates(task_col, keep="first").to_dict(
            orient="records"
        )
    }

    def specification(row: dict, suite_id: int, suite_name: str) -> dict:
        return {
            "suite_id": int(suite_id),
            "suite": suite_name,
            "task_id": int(row[task_col]),
            "dataset_id": int(row[data_col]),
            "manifest_instances": int(row["_instances"]),
            "manifest_features": int(row["_features"]),
            "manifest_raw_cells": int(row["_raw_cells"]),
            "manifest_minority_class": row["_minority"],
        }

    selected: list[dict] = []
    seen_datasets: set[int] = set()

    for suite_id, suite_name in SUITES:
        suite = openml.study.get_suite(suite_id)
        for task_id in map(int, suite.tasks):
            row = row_by_task.get(task_id)
            if row is None:
                continue
            dataset_id = int(row[data_col])
            if dataset_id in seen_datasets:
                continue
            seen_datasets.add(dataset_id)
            selected.append(specification(row, suite_id, suite_name))
            if len(selected) == limit:
                return selected

    for dataset_id in sorted(preferred_by_dataset):
        if dataset_id in seen_datasets:
            continue
        selected.append(
            specification(
                preferred_by_dataset[dataset_id],
                0,
                "OpenML_active_classification_fill",
            )
        )
        seen_datasets.add(dataset_id)
        if len(selected) == limit:
            return selected

    raise RuntimeError(
        f"Only {len(selected)} eligible unique classification datasets found; "
        f"need {limit}. Rejections: {rejected}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--shard-count", type=int, default=10)
    parser.add_argument("--min-instances", type=int, default=100)
    parser.add_argument("--max-instances", type=int, default=1_000_000)
    parser.add_argument("--max-features", type=int, default=5_000)
    parser.add_argument("--max-raw-cells", type=int, default=10_000_000)
    parser.add_argument("--min-minority-class", type=int, default=10)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("openml150_manifest.json"),
    )
    args = parser.parse_args()
    if args.shard_count < 1:
        raise ValueError("shard-count must be positive")
    constraints = {
        "min_instances": int(args.min_instances),
        "max_instances": int(args.max_instances),
        "max_features": int(args.max_features),
        "max_raw_cells": int(args.max_raw_cells),
        "min_minority_class": int(args.min_minority_class),
    }
    tasks = collect_tasks(args.limit, **constraints)
    tasks = _balance_for_modulo(tasks, args.shard_count)
    payload = {
        "suite_order": [
            {"id": suite_id, "name": name}
            for suite_id, name in SUITES
        ],
        "resource_constraints": constraints,
        "shard_count": int(args.shard_count),
        "datasets": tasks,
    }
    args.output.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    shard_loads = [0 for _ in range(args.shard_count)]
    for index, task in enumerate(tasks):
        shard_loads[index % args.shard_count] += int(task["manifest_raw_cells"])
    print(
        json.dumps(
            {
                "output": str(args.output),
                "unique_datasets": len(tasks),
                "first_dataset_id": tasks[0]["dataset_id"],
                "last_dataset_id": tasks[-1]["dataset_id"],
                "max_manifest_raw_cells": max(
                    task["manifest_raw_cells"] for task in tasks
                ),
                "shard_loads_raw_cells": shard_loads,
                "max_to_min_shard_load_ratio": (
                    max(shard_loads) / max(min(shard_loads), 1)
                ),
                "constraints": constraints,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
