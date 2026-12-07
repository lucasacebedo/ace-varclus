"""Time exact local search when trial moves use a rank-one eigenvalue bound.

The paired before/after record is
``benchmarks/results/rank_one_move_2026-12-07.json``. This script times the
tree on ``PYTHONPATH`` (or ``--src``). It does not claim a universal speedup.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np


def _samples(fn, repeats: int) -> list[float]:
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return samples


def _eigh_calls(fn) -> int:
    real = np.linalg.eigh
    calls = 0

    def spy(matrix, *args, **kwargs):
        nonlocal calls
        calls += 1
        return real(matrix, *args, **kwargs)

    np.linalg.eigh = spy
    try:
        fn()
    finally:
        np.linalg.eigh = real
    return calls


def _normal(rows: int, cols: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(rows, cols))


def _block(rows: int, groups: int, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(rows, groups))
    values = np.empty((rows, groups * width), dtype=np.float64)
    for group in range(groups):
        base = latent[:, group]
        for offset in range(width):
            values[:, group * width + offset] = base + rng.normal(scale=0.05, size=rows)
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.src is not None:
        sys.path.insert(0, str(args.src))

    from varclus_ace.clustering import cluster_variables

    def _record(fn) -> dict[str, object]:
        timed = _samples(fn, args.repeats)
        return {
            "seconds": timed,
            "median_seconds": float(np.median(timed)),
            "eigh_calls": _eigh_calls(fn),
            "partition": _partition(fn),
        }

    def _partition(fn) -> list[list[int]]:
        model = fn()
        return [[int(feature) for feature in cluster] for cluster in model.clusters]

    exact: dict[str, dict[str, object]] = {}
    for cols in (40, 80, 120, 160, 200):
        values = _normal(400, cols, 11)

        def run(values: np.ndarray = values):
            return cluster_variables(values, quality="exact", backend="python")

        exact[str(cols)] = _record(run)
        print(cols, exact[str(cols)]["median_seconds"], exact[str(cols)]["eigh_calls"], flush=True)

    wide = _normal(300, 150, 2)

    def one_split(values: np.ndarray = wide):
        return cluster_variables(
            values,
            quality="exact",
            backend="python",
            max_second_eigenvalue=0.0,
            max_clusters=2,
        )

    blocks = _block(200, 8, 6, 5)

    def block_run(values: np.ndarray = blocks):
        return cluster_variables(
            values,
            quality="exact",
            backend="python",
            max_clusters=8,
            max_second_eigenvalue=0.0,
        )

    result = {
        "exact_400_rows_seed_11": exact,
        "exact_one_split_300x150_seed_2": _record(one_split),
        "exact_block_200x48_seed_5": _record(block_run),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "repeats": args.repeats,
        "warmup_discarded": 1,
        "threads": 1,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
