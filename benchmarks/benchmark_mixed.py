"""Reproducible mixed-data preprocessing benchmark."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import varclus_ace
from varclus_ace import MixedDataEncoder, VarClusACE


def git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def peak_rss_mb() -> tuple[float | None, str]:
    try:
        import resource
    except ImportError:
        try:
            import psutil
        except ImportError:
            return None, "unavailable"
        rss = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
        return float(rss), "current_rss_psutil"

    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0), "peak_rss_resource"
    return raw / 1024.0, "peak_rss_resource"


def make_data(rows: int, numeric: int, categorical: int, seed: int):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=rows)
    data = {}
    for i in range(numeric):
        values = (0.7 if i < numeric // 2 else 0.1) * latent + rng.normal(size=rows)
        values[rng.random(rows) < 0.03] = np.nan
        data[f"num_{i:03d}"] = values
    for i in range(categorical):
        base = np.digitize(latent + rng.normal(scale=0.8, size=rows), [-0.5, 0.5])
        values = np.asarray([f"c{i}_{value}" for value in base], dtype=object)
        values[rng.random(rows) < 0.03] = None
        data[f"cat_{i:03d}"] = values
    logits = -1.0 + 1.1 * latent
    p = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(rows) < p).astype(np.int8)
    return pd.DataFrame(data), y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--numeric", type=int, default=120)
    parser.add_argument("--categorical", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--optimization", choices=["auto", "fast", "balanced", "thorough"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    X, y = make_data(args.rows, args.numeric, args.categorical, args.seed)

    encoder = MixedDataEncoder(optimization=args.optimization, n_jobs=args.n_jobs, random_state=args.seed)
    start = time.perf_counter()
    encoded = encoder.fit_transform(X, y)
    preprocessing_seconds = time.perf_counter() - start

    selector = VarClusACE(optimization=args.optimization, n_jobs=args.n_jobs, random_state=args.seed)
    start = time.perf_counter()
    selected = selector.fit_transform(X, y)
    total_seconds = time.perf_counter() - start

    memory_mb, memory_metric = peak_rss_mb()
    result = {
        "rows": args.rows,
        "numeric_features": args.numeric,
        "categorical_features": args.categorical,
        "encoded_shape": list(encoded.shape),
        "selected_shape": list(selected.shape),
        "preprocessing_seconds": preprocessing_seconds,
        "selector_seconds": total_seconds,
        "rows_features_per_second_preprocessing": args.rows
        * (args.numeric + args.categorical)
        / preprocessing_seconds,
        "memory_mb": memory_mb,
        "memory_metric": memory_metric,
        "python": platform.python_version(),
        "package_version": varclus_ace.__version__,
        "git_commit": git_commit(),
        "platform": platform.platform(),
        "requested_n_jobs": args.n_jobs,
        "resolved_n_jobs": encoder.n_jobs_,
        "optimization_requested": args.optimization,
        "optimization_resolved": encoder.optimization_,
        "quality_resolved": selector.quality_,
        "clustering_sample_rows": selector.clustering_sample_rows_,
        "backend": selector.backend_,
        "timings_seconds": selector.timings_,
        "selected_features": selector.selected_features_.tolist(),
    }
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
