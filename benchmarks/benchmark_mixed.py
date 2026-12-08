"""Reproducible mixed-data benchmark for the Python reference engine.

The single-shape command keeps the current defaults. ``--phases`` records absolute
wall time for preprocessing, the Python correlation used by ``cluster_variables``,
``_eigendecomposition`` and ``_refine_split`` at ``fast``, ``balanced`` and
``exact``, on widths well above 20 columns. That mode does not compute a speedup factor.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import varclus_ace
import varclus_ace._backend as correlation_backend
import varclus_ace.clustering as clustering
from varclus_ace import MixedDataEncoder, VarClusACE
from varclus_ace import __version__ as LIBRARY_VERSION

# Original-column widths. The historical shape is 12 numeric + 8 categorical.
DEFAULT_PHASE_WIDTHS = (80, 240, 500)
DEFAULT_PHASE_QUALITIES = ("fast", "balanced", "exact")
PHASE_ROWS_DEFAULT = 10_000
# (result key, module, attribute). cluster_variables calls _eigendecomposition
# and _refine_split directly. Its correlation call goes through
# correlation_matrix -> _python_correlation. _safe_correlation is the same
# formula but is not on that path; it is still timed.
_TIMED_TARGETS = (
    ("_safe_correlation", clustering, "_safe_correlation"),
    ("_eigendecomposition", clustering, "_eigendecomposition"),
    ("_refine_split", clustering, "_refine_split"),
    ("_python_correlation", correlation_backend, "_python_correlation"),
)


def git_commit() -> str | None:
    try:
        repo = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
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
        noise = latent + rng.normal(scale=0.8, size=rows)
        base = np.digitize(noise, [-0.5, 0.5])
        labels = np.array([f"c{i}_0", f"c{i}_1", f"c{i}_2"], dtype=object)
        values = labels[base]
        values[rng.random(rows) < 0.03] = None
        data[f"cat_{i:03d}"] = values
    logits = -1.0 + 1.1 * latent
    probability = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(rows) < probability).astype(np.int8)
    return pd.DataFrame(data), y


def _split_width(width: int) -> tuple[int, int]:
    if width < 2:
        raise ValueError("each width must be at least 2 columns.")
    categorical = max(1, width // 5)
    return width - categorical, categorical


class _CallTimer:
    def __init__(self) -> None:
        self.seconds = 0.0
        self.calls = 0

    def wrap(self, fn):
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.seconds += time.perf_counter() - start
                self.calls += 1

        return wrapped


def _install_timers() -> tuple[dict[str, _CallTimer], list[tuple[object, str, object]]]:
    timers: dict[str, _CallTimer] = {}
    originals: list[tuple[object, str, object]] = []
    for key, module, name in _TIMED_TARGETS:
        timer = _CallTimer()
        timers[key] = timer
        original = getattr(module, name)
        originals.append((module, name, original))
        setattr(module, name, timer.wrap(original))
    return timers, originals


def _restore_timers(originals: list[tuple[object, str, object]]) -> None:
    for module, name, fn in originals:
        setattr(module, name, fn)


def _run_shape(
    *,
    rows: int,
    numeric: int,
    categorical: int,
    quality: str,
    n_jobs: int,
    seed: int,
) -> dict[str, object]:
    frame, target = make_data(rows, numeric, categorical, seed)
    encoder = MixedDataEncoder(optimization="fast", n_jobs=n_jobs, random_state=seed)
    start = time.perf_counter()
    encoded = encoder.fit_transform(frame, target)
    preprocessing_seconds = time.perf_counter() - start

    timers, originals = _install_timers()
    selector = VarClusACE(
        optimization="fast",
        quality=quality,
        backend="python",
        n_jobs=n_jobs,
        random_state=seed,
    )
    try:
        start = time.perf_counter()
        selected = selector.fit_transform(frame, target)
        selector_seconds = time.perf_counter() - start
    finally:
        _restore_timers(originals)

    return {
        "rows": rows,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "width": numeric + categorical,
        "quality": quality,
        "resolved_quality": selector.quality_,
        "optimization": "fast",
        "resolved_optimization": selector.preprocessor_.optimization_,
        "backend": "python",
        "resolved_backend": selector.backend_,
        "n_jobs": n_jobs,
        "seed": seed,
        "encoded_shape": list(encoded.shape),
        "selected_shape": list(selected.shape),
        "n_active_features": int(len(selector.active_feature_indices_)),
        "n_clusters": int(len(selector.cluster_model_.clusters)),
        "preprocessing_seconds": preprocessing_seconds,
        "selector_seconds": selector_seconds,
        "safe_correlation_seconds": timers["_safe_correlation"].seconds,
        "safe_correlation_calls": timers["_safe_correlation"].calls,
        "python_correlation_seconds": timers["_python_correlation"].seconds,
        "python_correlation_calls": timers["_python_correlation"].calls,
        "eigendecomposition_seconds": timers["_eigendecomposition"].seconds,
        "eigendecomposition_calls": timers["_eigendecomposition"].calls,
        "refine_split_seconds": timers["_refine_split"].seconds,
        "refine_split_calls": timers["_refine_split"].calls,
    }


def _phase_document(runs: list[dict[str, object]], *, rows: int, n_jobs: int, seed: int) -> dict:
    memory_mb, memory_metric = peak_rss_mb()
    return {
        "note": (
            "Absolute wall-clock times of the unmodified Python reference engine. "
            "This file does not compute or claim a speedup factor."
        ),
        "library_version": LIBRARY_VERSION,
        "library_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "rows": rows,
        "n_jobs": n_jobs,
        "seed": seed,
        "optimization": "fast",
        "memory_mb": memory_mb,
        "memory_metric": memory_metric,
        "thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "timing_definition": {
            "preprocessing_seconds": (
                "Wall time of one MixedDataEncoder.fit_transform call before the selector."
            ),
            "selector_seconds": (
                "Wall time of VarClusACE.fit_transform, which fits the encoder again and then clusters."
            ),
            "safe_correlation_seconds": (
                "Sum of wall time inside clustering._safe_correlation during that selector fit. "
                "cluster_variables does not call it."
            ),
            "python_correlation_seconds": (
                "Sum of wall time inside _backend._python_correlation during that selector fit. "
                "That is the correlation cluster_variables builds when backend is python."
            ),
            "eigendecomposition_seconds": (
                "Sum of wall time inside clustering._eigendecomposition during that selector fit."
            ),
            "refine_split_seconds": (
                "Sum of wall time inside clustering._refine_split during that selector fit."
            ),
        },
        "runs": runs,
    }


def _run_historical(args: argparse.Namespace) -> dict[str, object]:
    frame, target = make_data(args.rows, args.numeric, args.categorical, args.seed)
    encoder = MixedDataEncoder(
        optimization=args.optimization,
        n_jobs=args.n_jobs,
        random_state=args.seed,
    )
    start = time.perf_counter()
    encoded = encoder.fit_transform(frame, target)
    preprocessing_seconds = time.perf_counter() - start

    selector = VarClusACE(
        optimization=args.optimization,
        n_jobs=args.n_jobs,
        random_state=args.seed,
    )
    start = time.perf_counter()
    selected = selector.fit_transform(frame, target)
    total_seconds = time.perf_counter() - start

    memory_mb, memory_metric = peak_rss_mb()
    return {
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


def _write(payload: dict, output: Path | None) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    print(text, end="")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--numeric", type=int, default=120)
    parser.add_argument("--categorical", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument(
        "--optimization",
        choices=["auto", "fast", "balanced", "thorough"],
        default="auto",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--phases",
        action="store_true",
        help=(
            "Time preprocessing, the Python correlation, _eigendecomposition and "
            "_refine_split for each quality and width. Does not report a speedup."
        ),
    )
    parser.add_argument(
        "--widths",
        type=int,
        nargs="+",
        default=list(DEFAULT_PHASE_WIDTHS),
        help="Original-column widths used with --phases. Each is split into numeric and categorical.",
    )
    parser.add_argument(
        "--qualities",
        nargs="+",
        choices=DEFAULT_PHASE_QUALITIES,
        default=list(DEFAULT_PHASE_QUALITIES),
    )
    args = parser.parse_args()
    if args.rows is None:
        args.rows = PHASE_ROWS_DEFAULT if args.phases else 100_000
    if args.phases and args.n_jobs is None:
        args.n_jobs = 1

    if not args.phases:
        _write(_run_historical(args), args.output)
        return

    runs: list[dict[str, object]] = []
    for width in args.widths:
        numeric, categorical = _split_width(width)
        for quality in args.qualities:
            print(
                f"timing rows={args.rows} width={width} quality={quality}",
                file=sys.stderr,
                flush=True,
            )
            runs.append(
                _run_shape(
                    rows=args.rows,
                    numeric=numeric,
                    categorical=categorical,
                    quality=quality,
                    n_jobs=args.n_jobs,
                    seed=args.seed,
                )
            )
    _write(
        _phase_document(runs, rows=args.rows, n_jobs=args.n_jobs, seed=args.seed),
        args.output,
    )


if __name__ == "__main__":
    main()
