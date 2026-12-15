"""Build the deterministic 150-dataset OpenML classification manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import openml
import pandas as pd
from openml.tasks import TaskType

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
    if not isinstance(listing, pd.DataFrame):
        # OpenML 0.14 and some transitional installations still return
        # {task_id: metadata}. Normalize without depending on deprecated flags.
        listing = pd.DataFrame.from_dict(listing, orient="index")
        if "tid" not in listing.columns and "task_id" not in listing.columns:
            listing["tid"] = listing.index
        listing = listing.reset_index(drop=True)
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("openml150_manifest.json"),
    )
    args = parser.parse_args()
    tasks = collect_tasks(args.limit)
    payload = {
        "suite_order": [
            {"id": suite_id, "name": name}
            for suite_id, name in SUITES
        ],
        "datasets": tasks,
    }
    args.output.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "unique_datasets": len(tasks),
                "first_dataset_id": tasks[0]["dataset_id"],
                "last_dataset_id": tasks[-1]["dataset_id"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
