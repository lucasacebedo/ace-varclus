#!/usr/bin/env python3
"""Benchmark the correlation backends without conflating downstream clustering."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from varclus_ace import gpu_info, native_version
from varclus_ace._backend import correlation_matrix


def make_matrix(rows: int, columns: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent_count = max(2, min(16, columns // 8 or 2))
    latent = rng.standard_normal((rows, latent_count))
    weights = rng.standard_normal((latent_count, columns))
    noise = rng.standard_normal((rows, columns)) * 0.25
    return np.asarray(latent @ weights + noise, dtype=np.float64, order="C")


def measure(X: np.ndarray, backend: str, repeats: int) -> dict[str, object]:
    durations: list[float] = []
    actual = None
    device = None
    reason = None
    reference = None

    for index in range(repeats + 1):
        start = time.perf_counter()
        matrix, decision = correlation_matrix(X, backend=backend)
        elapsed = time.perf_counter() - start
        if index:
            durations.append(elapsed)
        actual = decision.actual
        device = decision.device
        reason = decision.reason
        if reference is None:
            reference = matrix

    return {
        "requested": backend,
        "actual": actual,
        "device": device,
        "reason": reason,
        "median_seconds": statistics.median(durations),
        "min_seconds": min(durations),
        "max_seconds": max(durations),
        "repeats": repeats,
        "checksum": float(np.sum(reference)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--features", type=int, default=150)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    X = make_matrix(args.rows, args.features, args.seed)
    results = [measure(X, "python", args.repeats), measure(X, "rust", args.repeats)]

    info = gpu_info()
    # Always benchmark the GPU request. On machines without a usable adapter this
    # verifies the production fallback path and reports the actual CPU backend.
    results.append(measure(X, "gpu", args.repeats))

    baseline = float(results[0]["median_seconds"])
    for item in results:
        item["speedup_vs_python"] = baseline / float(item["median_seconds"])

    payload = {
        "rows": args.rows,
        "features": args.features,
        "seed": args.seed,
        "dtype": "float64 input; GPU kernel float32",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "native_version": native_version(),
        "gpu_info": info,
        "results": results,
    }

    text = json.dumps(payload, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
