"""Time exact clustering after each ordered cluster keeps one eigenpair.

The paired before/after record is
``benchmarks/results/eigenpair_reuse_2026-12-07.json``. This script times the
current tree only. It does not claim a universal speedup.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from varclus_ace.clustering import cluster_variables


def _matrix(rows: int, cols: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(rows, cols))


def _samples(fn, repeats: int) -> list[float]:
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    exact = {}
    for cols in (80, 120, 160, 200):
        values = _matrix(400, cols, 11)

        def run(values: np.ndarray = values) -> None:
            cluster_variables(values, quality="exact", backend="python")

        exact[str(cols)] = _samples(run, args.repeats)

    wide = _matrix(300, 150, 2)

    def one_split(values: np.ndarray = wide) -> None:
        cluster_variables(
            values,
            quality="exact",
            backend="python",
            max_second_eigenvalue=0.0,
            max_clusters=2,
        )

    result = {
        "exact_400_rows_seed_11_seconds": exact,
        "exact_one_split_300x150_seed_2_seconds": _samples(one_split, args.repeats),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "repeats": args.repeats,
        "warmup_discarded": 1,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
