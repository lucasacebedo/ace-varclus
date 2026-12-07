"""Backend planner for Python, Rust CPU, and GPU correlation kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from . import _native
except ImportError as exc:  # source-tree and unsupported-wheel fallback
    _native = None
    _NATIVE_IMPORT_ERROR: Exception | None = exc
else:
    _NATIVE_IMPORT_ERROR = None


@dataclass(frozen=True)
class BackendDecision:
    requested: str
    actual: str
    device: str | None = None
    reason: str | None = None


def native_available() -> bool:
    return _native is not None


def native_version() -> str | None:
    return None if _native is None else str(_native.native_version())


def gpu_info() -> dict[str, Any]:
    if _native is None:
        return {
            "available": False,
            "name": None,
            "backend": None,
            "device_type": None,
            "reason": str(_NATIVE_IMPORT_ERROR) if _NATIVE_IMPORT_ERROR else "native extension unavailable",
        }
    available, name, backend, device_type = _native.gpu_info()
    return {
        "available": bool(available),
        "name": name or None,
        "backend": backend or None,
        "device_type": device_type if available else None,
        "reason": None if available else (device_type or "no usable GPU adapter"),
    }


def _python_correlation(X: np.ndarray) -> np.ndarray:
    values = np.asarray(X, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("X must be two-dimensional.")
    if values.shape[1] == 0:
        return np.empty((0, 0), dtype=np.float64)
    means = values.mean(axis=0)
    centered = values - means
    scales = np.sqrt(np.mean(centered * centered, axis=0))
    scales = np.where(scales > np.finfo(np.float64).eps, scales, 1.0)
    standardized = centered / scales
    corr = standardized.T @ standardized / max(values.shape[0], 1)
    corr = np.clip((corr + corr.T) * 0.5, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _gpu_worthwhile(rows: int, cols: int) -> bool:
    # Conservative alpha threshold: avoid device startup/transfer overhead on small matrices.
    return cols >= 48 and rows * cols * cols >= 50_000_000


def correlation_matrix(
    X: np.ndarray,
    *,
    backend: str = "auto",
) -> tuple[np.ndarray, BackendDecision]:
    if backend not in {"auto", "python", "rust", "gpu"}:
        raise ValueError("backend must be 'auto', 'python', 'rust', or 'gpu'.")

    values = np.asarray(X, dtype=np.float64, order="C")
    if values.ndim != 2:
        raise ValueError("X must be two-dimensional.")
    if not np.isfinite(values).all():
        raise ValueError("Correlation backend requires finite values.")

    rows, cols = values.shape

    if backend == "python":
        return _python_correlation(values), BackendDecision("python", "python")

    if _native is None:
        if backend in {"rust", "gpu"}:
            raise RuntimeError(
                f"backend={backend!r} requires the native extension; "
                f"import failed with: {_NATIVE_IMPORT_ERROR}"
            )
        return (
            _python_correlation(values),
            BackendDecision("auto", "python", reason="native extension unavailable"),
        )

    if backend == "rust":
        corr = np.asarray(_native.correlation_cpu(values), dtype=np.float64)
        return corr, BackendDecision("rust", "rust")

    if backend == "gpu":
        info = gpu_info()
        if not info["available"]:
            raise RuntimeError(f"No usable GPU backend: {info['reason']}")
        gpu_values = np.asarray(values, dtype=np.float32, order="C")
        corr = np.asarray(_native.correlation_gpu(gpu_values), dtype=np.float64)
        corr = np.clip((corr + corr.T) * 0.5, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        return corr, BackendDecision(
            "gpu",
            "gpu",
            device=f"{info['name']} [{info['backend']}]",
        )

    if not _gpu_worthwhile(rows, cols):
        corr = np.asarray(_native.correlation_cpu(values), dtype=np.float64)
        return corr, BackendDecision(
            "auto",
            "rust",
            reason="GPU workload below break-even heuristic",
        )

    info = gpu_info()
    if info["available"]:
        try:
            gpu_values = np.asarray(values, dtype=np.float32, order="C")
            corr = np.asarray(_native.correlation_gpu(gpu_values), dtype=np.float64)
            corr = np.clip((corr + corr.T) * 0.5, -1.0, 1.0)
            np.fill_diagonal(corr, 1.0)
            return corr, BackendDecision(
                "auto",
                "gpu",
                device=f"{info['name']} [{info['backend']}]",
                reason="GPU workload threshold reached",
            )
        except RuntimeError as error:
            corr = np.asarray(_native.correlation_cpu(values), dtype=np.float64)
            return corr, BackendDecision(
                "auto",
                "rust",
                reason=f"GPU attempt failed; Rust CPU fallback: {error}",
            )

    corr = np.asarray(_native.correlation_cpu(values), dtype=np.float64)
    return corr, BackendDecision(
        "auto",
        "rust",
        reason=f"GPU unavailable: {info['reason']}",
    )
