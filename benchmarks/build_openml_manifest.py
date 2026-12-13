"""Build the deterministic 150-dataset OpenML classification manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import openml

SUITES = (
    (99, "OpenML-CC18"),
    (454, "New_OpenML_Suite_2025_classification"),
    (271, "AutoML_Benchmark_All_Classification"),
)


def collect_tasks(limit: int) -> list[dict]:
    selected: list[dict] = []
    seen_datasets: set[int] = set()
    for suite_id, suite_name in SUITES:
        suite = openml.study.get_suite(suite_id)
        task_ids = [int(value) for value in suite.tasks]
        task_objects = openml.tasks.get_tasks(
            task_ids,
            download_data=False,
            download_qualities=False,
        )
        for task in task_objects:
            task_id_value = getattr(task, "id", None)
            if task_id_value is None:
                task_id_value = getattr(task, "task_id", None)
            dataset_id_value = getattr(task, "dataset_id", None)
            if dataset_id_value is None:
                dataset_id_value = getattr(task, "data_set_id", None)
            if task_id_value is None or dataset_id_value is None:
                raise RuntimeError(
                    f"OpenML task metadata missing ids in suite {suite_id}"
                )
            task_id = int(task_id_value)
            dataset_id = int(dataset_id_value)
            if dataset_id in seen_datasets:
                continue
            seen_datasets.add(dataset_id)
            selected.append(
                {
                    "suite_id": int(suite_id),
                    "suite": suite_name,
                    "task_id": task_id,
                    "dataset_id": dataset_id,
                }
            )
            if len(selected) == limit:
                return selected
    raise RuntimeError(
        f"Only {len(selected)} unique classification datasets found; need {limit}."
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
