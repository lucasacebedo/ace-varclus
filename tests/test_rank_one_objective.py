"""Trial moves bound the leading eigenvalue and verify accepts with eigh."""

from __future__ import annotations

import numpy as np
import pytest

from varclus_ace.clustering import (
    _MOVE_TOLERANCE,
    _cluster_factors,
    _ensure_eigen,
    _rank_one_border_upper,
    _rank_one_removal_upper,
    _trial_principal_objective,
    cluster_variables,
)


def test_move_tolerance_stays_at_1e_10() -> None:
    assert _MOVE_TOLERANCE == 1e-10


def _symmetric(rng: np.random.Generator, width: int, kind: str) -> np.ndarray:
    raw = rng.normal(size=(width, width))
    matrix = (raw + raw.T) * 0.5
    if kind == "correlation":
        scale = np.sqrt(np.clip(np.diag(matrix), 1e-8, None))
        matrix = matrix / np.outer(scale, scale)
        matrix = np.clip(matrix, -1.0, 1.0)
        np.fill_diagonal(matrix, 1.0)
    elif kind == "covariance":
        matrix = matrix @ matrix.T
    return matrix


def test_rank_one_bounds_dominate_the_reference_eigenvalue() -> None:
    rng = np.random.default_rng(7)
    for width in (1, 2, 3, 5, 12, 21):
        for kind in ("indefinite", "correlation", "covariance"):
            if width == 1 and kind == "indefinite":
                matrix = np.array([[rng.normal()]], dtype=np.float64)
            else:
                matrix = _symmetric(rng, width, kind)
            factors = _ensure_eigen(_cluster_factors(matrix, list(range(width)), None))
            if width >= 2:
                for position in range(width):
                    kept = [index for index in range(width) if index != position]
                    exact = float(np.linalg.eigvalsh(matrix[np.ix_(kept, kept)])[-1])
                    bound = _rank_one_removal_upper(factors, position)
                    assert bound >= exact - 1e-8
            extra = rng.normal(size=width)
            diagonal = float(abs(rng.normal()) + 0.1)
            if kind == "correlation":
                extra = np.clip(extra, -1.0, 1.0)
                diagonal = 1.0
            bordered = np.zeros((width + 1, width + 1), dtype=np.float64)
            bordered[:width, :width] = matrix
            bordered[:width, width] = extra
            bordered[width, :width] = extra
            bordered[width, width] = diagonal
            exact = float(np.linalg.eigvalsh(bordered)[-1])
            bound = _rank_one_border_upper(
                float(factors.dominant_value),
                float(factors.top_values[1]),
                diagonal,
                extra,
                np.asarray(factors.dominant_vector, dtype=np.float64),
            )
            assert bound >= exact - 1e-8


def _block_matrix(rows: int, groups: int, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(rows, groups))
    values = np.empty((rows, groups * width), dtype=np.float64)
    for group in range(groups):
        for offset in range(width):
            values[:, group * width + offset] = latent[:, group] + rng.normal(scale=0.05, size=rows)
    return values


def _fit_pair(values: np.ndarray, **kwargs: object) -> tuple[object, object]:
    from varclus_ace import clustering as clustering_mod

    gated = cluster_variables(values, backend="python", **kwargs)
    real_trial = clustering_mod._trial_principal_objective

    def _verify_every_trial(*args: object, **kwargs: object) -> float:
        return float("inf")

    clustering_mod._trial_principal_objective = _verify_every_trial
    try:
        verified = cluster_variables(values, backend="python", **kwargs)
    finally:
        clustering_mod._trial_principal_objective = real_trial
    return gated, verified


def test_rank_one_gate_matches_full_eigh_search() -> None:
    rng = np.random.default_rng(4)
    cases = [
        (rng.normal(size=(70, 16)), {"quality": "exact"}),
        (rng.normal(size=(70, 16)), {"quality": "balanced"}),
        (rng.normal(size=(50, 10)), {"quality": "exact", "matrix": "covariance"}),
        (
            _block_matrix(80, 4, 4, 9),
            {"quality": "exact", "max_clusters": 4, "max_second_eigenvalue": 0.0},
        ),
        (
            rng.normal(size=(40, 8)),
            {"quality": "exact", "proportion": 0.6},
        ),
    ]
    for values, kwargs in cases:
        gated, verified = _fit_pair(values, **kwargs)
        assert gated.clusters == verified.clusters
        np.testing.assert_allclose(
            gated.cluster_table[["eigenvalue_1", "eigenvalue_2"]].to_numpy(),
            verified.cluster_table[["eigenvalue_1", "eigenvalue_2"]].to_numpy(),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            gated.feature_table[["rs_own", "rs_nearest", "component_loading"]].to_numpy(),
            verified.feature_table[["rs_own", "rs_nearest", "component_loading"]].to_numpy(),
            rtol=0.0,
            atol=0.0,
        )


def test_fast_and_centroid_do_not_use_the_rank_one_trial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from varclus_ace import clustering as clustering_mod

    def _forbidden(*args: object, **kwargs: object) -> float:
        raise AssertionError("this path does not evaluate a principal trial move")

    monkeypatch.setattr(clustering_mod, "_trial_principal_objective", _forbidden)
    values = np.random.default_rng(6).normal(size=(40, 8))
    cluster_variables(values, quality="fast", backend="python")
    cluster_variables(values, quality="exact", component="centroid", backend="python")


def test_hopeless_block_moves_skip_eigh(monkeypatch: pytest.MonkeyPatch) -> None:
    from varclus_ace import clustering as clustering_mod

    values = _block_matrix(120, 6, 5, 2)
    kwargs = {
        "quality": "exact",
        "backend": "python",
        "max_clusters": 6,
        "max_second_eigenvalue": 0.0,
    }
    real_eigh = np.linalg.eigh
    counts = {"n": 0}

    def spy_eigh(matrix, *args, **kwargs):
        counts["n"] += 1
        return real_eigh(matrix, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "eigh", spy_eigh)
    gated = cluster_variables(values, **kwargs)
    gated_calls = counts["n"]

    monkeypatch.setattr(
        clustering_mod,
        "_trial_principal_objective",
        lambda *args, **kwargs: float("inf"),
    )
    counts["n"] = 0
    verified = cluster_variables(values, **kwargs)
    assert gated.clusters == verified.clusters
    assert gated_calls < counts["n"]


def test_trial_objective_uses_cached_eigenpairs_without_eigh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(1)
    values = rng.normal(size=(30, 6))
    values = (values - values.mean(0)) / values.std(0)
    matrix = values.T @ values / values.shape[0]
    cache: dict = {}
    left, right = [0, 1, 2], [3, 4, 5]
    _ensure_eigen(_cluster_factors(matrix, left, cache))
    _ensure_eigen(_cluster_factors(matrix, right, cache))

    def _forbidden(*args, **kwargs):
        raise AssertionError("a rejected-sized trial must not decompose a matrix")

    monkeypatch.setattr(np.linalg, "eigh", _forbidden)
    estimate = _trial_principal_objective(matrix, left, right, 0, cache)
    assert np.isfinite(estimate)
