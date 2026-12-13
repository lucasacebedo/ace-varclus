import numpy as np
import pytest

import varclus_ace._backend as backend_mod
import varclus_ace._native as native_mod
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
    assert native_version() == "0.5.0-alpha.3"


def test_rust_correlation_matches_python_reference():
    X = _matrix()
    python_model = cluster_variables(X, quality="fast", backend="python")
    rust_model = cluster_variables(X, quality="fast", backend="rust")

    assert rust_model.backend == "rust"
    assert rust_model.partition_backend == "rust"
    assert python_model.partition_backend == "python"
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



def test_native_collapse_projector_reuses_training_axis():
    rng = np.random.default_rng(20261213)
    encoded = np.ascontiguousarray(rng.normal(size=(240, 4)), dtype=np.float64)
    encoded[:, 1] = 0.8 * encoded[:, 0] + 0.2 * encoded[:, 1]
    encoded[:, 3] = 0.7 * encoded[:, 2] + 0.3 * encoded[:, 3]
    groups = np.asarray([0, 0, 1, 1], dtype=np.int64)

    projector, fitted = native_mod.fit_collapse_projector(encoded, groups, 2)
    transformed = projector.transform(encoded)

    assert fitted.shape == (240, 2)
    assert transformed.shape == (240, 2)
    assert np.isfinite(fitted).all()
    np.testing.assert_allclose(transformed, fitted, rtol=1e-12, atol=1e-12)


def test_native_incremental_residual_scores_and_updates():
    rng = np.random.default_rng(20261213)
    matrix = np.ascontiguousarray(rng.normal(size=(400, 6)), dtype=np.float64)
    target = np.ascontiguousarray(
        (matrix[:, 0] + 0.4 * matrix[:, 1] > 0).astype(np.float64)
    )
    rows = list(range(matrix.shape[0]))
    features = list(range(matrix.shape[1]))

    state = native_mod.prepare_incremental_residual(
        matrix,
        target,
        rows,
        features,
    )
    before = np.asarray(state.scores(features), dtype=np.float64)
    state.update(0)
    after = np.asarray(state.scores(features), dtype=np.float64)

    assert before.shape == (6,)
    assert after.shape == (6,)
    assert np.isfinite(before).all()
    assert np.isfinite(after).all()
    assert after[0] <= before[0] + 1e-12
