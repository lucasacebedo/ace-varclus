import numpy as np
import pytest

import varclus_ace._backend as backend_mod
import varclus_ace._native_kernels as kernels
from varclus_ace import VarClusACE, gpu_info, native_available, native_version
from varclus_ace.clustering import cluster_variables


def _matrix(rows: int = 500, cols: int = 12, seed: int = 91) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(rows, 3))
    weights = rng.normal(size=(3, cols))
    noise = rng.normal(scale=0.15, size=(rows, cols))
    return latent @ weights + noise


def test_native_extension_is_built_in_package_ci():
    assert native_available()
    assert native_version() == "0.4.0-alpha.5"


def test_rust_correlation_matches_python_reference():
    X = _matrix()
    python_model = cluster_variables(X, quality="fast", backend="python")
    rust_model = cluster_variables(X, quality="fast", backend="rust")

    assert rust_model.backend == "rust"
    np.testing.assert_allclose(
        rust_model.correlation,
        python_model.correlation,
        rtol=1e-10,
        atol=1e-10,
    )
    assert rust_model.clusters == python_model.clusters


def test_auto_backend_prefers_rust_for_small_problem():
    X = _matrix(rows=300, cols=8)
    model = cluster_variables(X, quality="fast", backend="auto")

    assert model.backend == "rust"
    assert model.backend_reason is not None


def test_auto_backend_prefers_numpy_blas_above_the_rust_crossover():
    X = _matrix(rows=5_000, cols=24)
    model = cluster_variables(X, quality="fast", backend="auto")

    assert model.backend == "python"
    assert model.backend_reason is not None
    assert "NumPy" in model.backend_reason


def test_auto_backend_uses_cpu_without_probing_gpu(monkeypatch):
    X = _matrix(rows=1_000, cols=256)
    monkeypatch.setattr(backend_mod, "_native", object())

    def fail_if_gpu_called(*_args, **_kwargs):
        raise AssertionError("automatic dispatch should not probe or call a GPU")

    monkeypatch.setattr(backend_mod, "gpu_info", fail_if_gpu_called)
    monkeypatch.setattr(backend_mod, "_gpu_correlation", fail_if_gpu_called)
    _, decision = backend_mod.correlation_matrix(X)

    assert decision.actual == "python"
    assert decision.reason.startswith("automatic CPU selection")


def test_selector_reports_backend_telemetry():
    X = _matrix(rows=350, cols=10)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    selector = VarClusACE(
        backend="rust",
        optimization="fast",
        quality="fast",
        n_jobs=1,
    ).fit(X, y)

    assert selector.backend_ == "rust"
    assert selector.native_available_ is True
    assert selector.diagnostics_["backend"] == "rust"
    assert "gpu_used" in selector.diagnostics_


def test_gpu_info_has_stable_schema():
    info = gpu_info()
    assert set(info) == {
        "available",
        "name",
        "backend",
        "device_type",
        "reason",
    }
    assert isinstance(info["available"], bool)


def test_explicit_gpu_mode_falls_back_to_cpu_when_no_hardware_adapter():
    info = gpu_info()
    if info["available"]:
        pytest.skip("CI/runtime exposes a real GPU adapter.")
    X = _matrix(rows=100, cols=6)
    model = cluster_variables(X, quality="fast", backend="gpu")

    assert model.backend in {"rust", "python"}
    assert model.backend_reason is not None
    assert "GPU unavailable" in model.backend_reason


def test_gpu_correlation_matches_reference_when_hardware_available():
    info = gpu_info()
    if not info["available"]:
        pytest.skip(f"No hardware GPU adapter in this runner: {info['reason']}")

    X = _matrix(rows=400, cols=10)
    python_model = cluster_variables(X, quality="fast", backend="python")
    gpu_model = cluster_variables(X, quality="fast", backend="gpu")

    assert gpu_model.backend == "gpu"
    assert gpu_model.device is not None
    np.testing.assert_allclose(
        gpu_model.correlation,
        python_model.correlation,
        rtol=2e-4,
        atol=2e-4,
    )


def test_broken_rust_backend_is_attempted_once_then_falls_back_to_numpy(monkeypatch):
    class BrokenNative:
        def __init__(self):
            self.calls = 0

        def correlation_cpu(self, values):
            self.calls += 1
            raise RuntimeError("synthetic Rust failure")

    fake = BrokenNative()
    monkeypatch.setattr(backend_mod, "_native", fake)
    X = _matrix(rows=120, cols=7)

    corr, decision = backend_mod.correlation_matrix(X, backend="rust")

    assert fake.calls == 1
    assert decision.actual == "python"
    assert "Rust backend failed" in decision.reason
    assert "NumPy CPU fallback" in decision.reason
    np.testing.assert_allclose(corr, backend_mod._python_correlation(X))


def test_nonfinite_native_correlation_is_rejected_and_falls_back(monkeypatch):
    class NonFiniteNative:
        def correlation_cpu(self, values):
            cols = values.shape[1]
            return np.full((cols, cols), np.nan)

    monkeypatch.setattr(backend_mod, "_native", NonFiniteNative())
    X = _matrix(rows=100, cols=6)

    corr, decision = backend_mod.correlation_matrix(X, backend="rust")

    assert decision.actual == "python"
    assert "non-finite" in decision.reason
    assert np.isfinite(corr).all()


def test_gpu_runtime_failure_falls_back_to_rust_cpu(monkeypatch):
    class BrokenGpuNative:
        def gpu_info(self):
            return True, "fake-gpu", "fake", "discrete"

        def correlation_gpu(self, values):
            raise RuntimeError("synthetic GPU failure")

        def correlation_cpu(self, values):
            return backend_mod._python_correlation(values)

    monkeypatch.setattr(backend_mod, "_native", BrokenGpuNative())
    monkeypatch.setattr(kernels, "_native", None)
    X = _matrix(rows=150, cols=8)

    corr, decision = backend_mod.correlation_matrix(X, backend="gpu")

    assert decision.actual == "rust"
    assert "GPU attempt failed" in decision.reason
    assert "Rust CPU fallback" in decision.reason
    np.testing.assert_allclose(corr, backend_mod._python_correlation(X))


def test_python_correlation_of_zero_rows_is_identity():
    X = np.empty((0, 5), dtype=np.float64)
    corr, decision = backend_mod.correlation_matrix(X, backend="python")

    assert decision.actual == "python"
    np.testing.assert_array_equal(corr, np.eye(5))
