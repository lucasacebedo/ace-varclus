"""Measure the default selector's selected-column transform against full encoding.

Run from the repository root after installing the package. The two paths use
the same fitted selector, input and native extension; their outputs must match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def make_frame(rows: int, columns: int, seed: int, kind: str) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal(rows)
    if kind == "numeric":
        values = latent[:, None] + rng.standard_normal((rows, columns)) * 0.001
        frame = pd.DataFrame(values, columns=[f"x{i:03d}" for i in range(columns)])
    else:
        levels = np.asarray(["low", "middle", "high"], dtype=object)
        values = levels[np.digitize(latent, [-0.5, 0.5])]
        frame = pd.DataFrame({f"c{i:03d}": values for i in range(columns)})
    target = (latent > 0).astype(np.int8)
    return frame, target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, help="optional source tree to import")
    parser.add_argument("--fit-rows", type=int, default=1000)
    parser.add_argument("--transform-rows", type=int, default=50000)
    parser.add_argument("--features", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--kind", choices=("numeric", "categorical"), default="numeric")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.src is not None:
        sys.path.insert(0, str(args.src))

    from varclus_ace import VarClusACE, native_version

    fit_frame, y = make_frame(args.fit_rows, args.features, 42, args.kind)
    transform_frame, _ = make_frame(args.transform_rows, args.features, 43, args.kind)
    selector = VarClusACE()

    start = time.perf_counter()
    selector.fit(fit_frame, y)
    fit_seconds = time.perf_counter() - start

    output = selector.transform(transform_frame)
    samples = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        output = selector.transform(transform_frame)
        samples.append(time.perf_counter() - start)
    output_values = np.asarray(output)
    full_samples = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        full_output = selector.preprocessor_.transform(transform_frame)[
            :, selector.selected_encoded_indices_
        ]
        full_samples.append(time.perf_counter() - start)
    output_equal = bool(np.array_equal(output_values, full_output, equal_nan=True))
    if not output_equal:
        raise RuntimeError("Selected-column transform differs from full encoding.")
    selected_median = statistics.median(samples)
    full_median = statistics.median(full_samples)

    result = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "native_version": native_version(),
        "kind": args.kind,
        "fit_shape": [args.fit_rows, args.features],
        "transform_shape": [args.transform_rows, args.features],
        "output_shape": list(output.shape),
        "selected_features": selector.selected_features_.tolist(),
        "selected_feature_fraction": len(selector.selected_features_) / args.features,
        "backend": selector.backend_,
        "quality": selector.quality_,
        "fit_seconds": fit_seconds,
        "transform_seconds": samples,
        "transform_median_seconds": selected_median,
        "output_checksum": float(output_values.sum()),
        "output_sha256": hashlib.sha256(output_values.tobytes()).hexdigest(),
        "full_transform_reference": {
            "median_seconds": full_median,
            "seconds": full_samples,
            "output_equal": output_equal,
            "output_sha256": hashlib.sha256(full_output.tobytes()).hexdigest(),
        },
        "speedup_vs_full_transform": full_median / selected_median,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
