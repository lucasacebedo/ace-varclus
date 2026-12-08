"""Backend planner for Python, Rust CPU, and GPU correlation kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._native_kernels import prefer_rust_gram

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
    try:
        available, name, backend, device_type = _native.gpu_info()
    except Exception as error:  # device discovery must never make the estimator unusable
        return {
            "available": False,
            "name": None,
            "backend": None,
            "device_type": None,
            "reason": f"GPU discovery failed: {error}",
        }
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
    if values.shape[0] == 0:
        return np.eye(values.shape[1], dtype=np.float64)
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


def _validate_correlation_result(corr: Any, cols: int) -> np.ndarray:
    result = np.asarray(corr, dtype=np.float64)
    if result.shape != (cols, cols):
        raise RuntimeError(
            f"Correlation backend returned shape {result.shape}; expected {(cols, cols)}."
        )
    if not np.isfinite(result).all():
        raise RuntimeError("Correlation backend returned non-finite values.")
    result = np.clip((result + result.T) * 0.5, -1.0, 1.0)
    np.fill_diagonal(result, 1.0)
    return result


def _rust_correlation(values: np.ndarray) -> np.ndarray:
    return _validate_correlation_result(_native.correlation_cpu(values), values.shape[1])


def _cpu_fallback(
    values: np.ndarray,
    *,
    requested: str,
    reason: str,
    try_native: bool = True,
) -> tuple[np.ndarray, BackendDecision]:
    """Use the measured CPU Gram winner and never fail because acceleration is absent."""
    rows, cols = values.shape
    if try_native and prefer_rust_gram(rows, cols):
        try:
            corr = _rust_correlation(values)
            return corr, BackendDecision(requested, "rust", reason=f"{reason}; Rust CPU fallback")
        except Exception as error:
            reason = f"{reason}; Rust CPU fallback failed: {error}"

    corr = _python_correlation(values)
    return corr, BackendDecision(requested, "python", reason=f"{reason}; NumPy CPU fallback")


def _gpu_correlation(values: np.ndarray) -> np.ndarray:
    gpu_values = np.asarray(values, dtype=np.float32, order="C")
    return _validate_correlation_result(
        _native.correlation_gpu(gpu_values),
        values.shape[1],
    )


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
        return _cpu_fallback(
            values,
            requested=backend,
            reason="native extension unavailable",
        )

    if backend == "rust":
        try:
            corr = _validate_correlation_result(
                _native.correlation_cpu(values),
                cols,
            )
            return corr, BackendDecision("rust", "rust")
        except Exception as error:
            return _cpu_fallback(
                values,
                requested="rust",
                reason=f"Rust backend failed: {error}",
                try_native=False,
            )

    if backend == "gpu":
        info = gpu_info()
        if not info["available"]:
            return _cpu_fallback(
                values,
                requested="gpu",
                reason=f"GPU unavailable: {info['reason']}",
            )
        try:
            corr = _gpu_correlation(values)
            return corr, BackendDecision(
                "gpu",
                "gpu",
                device=f"{info['name']} [{info['backend']}]",
            )
        except Exception as error:
            return _cpu_fallback(
                values,
                requested="gpu",
                reason=f"GPU attempt failed: {error}",
            )

    if not _gpu_worthwhile(rows, cols):
        return _cpu_fallback(
            values,
            requested="auto",
            reason="GPU workload below break-even heuristic",
        )

    info = gpu_info()
    if info["available"]:
        try:
            corr = _gpu_correlation(values)
            return corr, BackendDecision(
                "auto",
                "gpu",
                device=f"{info['name']} [{info['backend']}]",
                reason="GPU workload threshold reached",
            )
        except Exception as error:
            return _cpu_fallback(
                values,
                requested="auto",
                reason=f"GPU attempt failed: {error}",
            )

    return _cpu_fallback(
        values,
        requested="auto",
        reason=f"GPU unavailable: {info['reason']}",
    )
