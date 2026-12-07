"""Numerical variable-clustering core used by :class:`VarClusACE`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._backend import correlation_matrix

_EPS = np.finfo(np.float64).eps


@dataclass
class ClusterModel:
    clusters: list[list[int]]
    correlation: np.ndarray
    feature_table: pd.DataFrame
    cluster_table: pd.DataFrame
    backend: str = "python"
    device: str | None = None
    backend_reason: str | None = None


def _safe_correlation(X: np.ndarray) -> np.ndarray:
    values = np.asarray(X, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("X must be two-dimensional.")
    if values.shape[1] == 0:
        return np.empty((0, 0), dtype=np.float64)
    means = values.mean(axis=0)
    centered = values - means
    scales = np.sqrt(np.mean(centered * centered, axis=0))
    scales = np.where(scales > _EPS, scales, 1.0)
    standardized = centered / scales
    corr = standardized.T @ standardized / max(values.shape[0], 1)
    corr = np.clip((corr + corr.T) * 0.5, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _eigendecomposition(sub_corr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if sub_corr.shape[0] == 1:
        return np.asarray([1.0, 0.0]), np.asarray([[1.0, 0.0]])
    vals, vecs = np.linalg.eigh(sub_corr)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    if vals.size == 1:
        vals = np.append(vals, 0.0)
        vecs = np.column_stack([vecs, np.zeros(vecs.shape[0])])
    return vals[:2], vecs[:, :2]


def _quartimax_two(loadings: np.ndarray) -> np.ndarray:
    if loadings.shape[1] < 2:
        return loadings
    angles = np.linspace(-np.pi / 4.0, np.pi / 4.0, 181)
    cosines = np.cos(angles)
    sines = np.sin(angles)
    first = loadings[:, 0][:, None] * cosines + loadings[:, 1][:, None] * sines
    second = -loadings[:, 0][:, None] * sines + loadings[:, 1][:, None] * cosines
    objective = np.sum(first**4 + second**4, axis=0)
    idx = int(np.argmax(objective))
    rotation = np.asarray([[cosines[idx], -sines[idx]], [sines[idx], cosines[idx]]])
    return loadings @ rotation


def _component_correlations(sub_corr: np.ndarray, vector: np.ndarray) -> np.ndarray:
    variance = float(vector.T @ sub_corr @ vector)
    if variance <= _EPS:
        return np.zeros(sub_corr.shape[0], dtype=np.float64)
    return (sub_corr @ vector) / np.sqrt(variance)


def _initial_split(corr: np.ndarray, cluster: list[int]) -> tuple[list[int], list[int]]:
    sub = corr[np.ix_(cluster, cluster)]
    _, vectors = _eigendecomposition(sub)
    rotated = _quartimax_two(vectors)
    c1 = np.abs(_component_correlations(sub, rotated[:, 0]))
    c2 = np.abs(_component_correlations(sub, rotated[:, 1]))
    left = [feature for feature, first, second in zip(cluster, c1, c2) if first >= second]
    right = [feature for feature, first, second in zip(cluster, c1, c2) if first < second]
    if not left or not right:
        order = np.argsort(c1 - c2)
        midpoint = max(1, len(order) // 2)
        right = [cluster[int(i)] for i in order[:midpoint]]
        left = [cluster[int(i)] for i in order[midpoint:]]
    return left, right


def _leading_component(corr: np.ndarray, cluster: list[int]) -> tuple[np.ndarray, float]:
    if len(cluster) == 1:
        return np.asarray([1.0]), 1.0
    sub = corr[np.ix_(cluster, cluster)]
    vals, vecs = np.linalg.eigh(sub)
    idx = int(np.argmax(vals))
    return vecs[:, idx], float(vals[idx])


def _objective(corr: np.ndarray, left: list[int], right: list[int]) -> float:
    total = 0.0
    for cluster in (left, right):
        if cluster:
            total += _leading_component(corr, cluster)[1]
    return total


def _refine_split(
    corr: np.ndarray,
    left: list[int],
    right: list[int],
    *,
    quality: str,
    max_iter: int = 30,
) -> tuple[list[int], list[int]]:
    all_features = left + right
    for _ in range(max_iter):
        old = (tuple(sorted(left)), tuple(sorted(right)))
        left_vector, _ = _leading_component(corr, left)
        right_vector, _ = _leading_component(corr, right)

        left_scores: dict[int, float] = {}
        right_scores: dict[int, float] = {}
        for feature in all_features:
            corr_left = corr[np.ix_([feature], left)].ravel()
            var_left = float(
                left_vector.T @ corr[np.ix_(left, left)] @ left_vector
            )
            left_scores[feature] = (
                float(corr_left @ left_vector) ** 2 / max(var_left, _EPS)
            )
            corr_right = corr[np.ix_([feature], right)].ravel()
            var_right = float(
                right_vector.T @ corr[np.ix_(right, right)] @ right_vector
            )
            right_scores[feature] = (
                float(corr_right @ right_vector) ** 2 / max(var_right, _EPS)
            )

        proposed_left = [f for f in all_features if left_scores[f] >= right_scores[f]]
        proposed_right = [f for f in all_features if left_scores[f] < right_scores[f]]
        if proposed_left and proposed_right:
            left, right = proposed_left, proposed_right

        if quality in {"balanced", "exact"}:
            current = _objective(corr, left, right)
            ambiguity = sorted(
                all_features,
                key=lambda f: abs(left_scores[f] - right_scores[f]),
            )
            if quality == "balanced":
                ambiguity = ambiguity[: max(8, int(np.sqrt(len(all_features)) * 2))]
            improved = True
            while improved:
                improved = False
                for feature in ambiguity:
                    if feature in left and len(left) > 1:
                        candidate_left = [f for f in left if f != feature]
                        candidate_right = right + [feature]
                    elif feature in right and len(right) > 1:
                        candidate_right = [f for f in right if f != feature]
                        candidate_left = left + [feature]
                    else:
                        continue
                    candidate = _objective(corr, candidate_left, candidate_right)
                    if candidate > current + 1e-10:
                        left, right, current = candidate_left, candidate_right, candidate
                        improved = True
        new = (tuple(sorted(left)), tuple(sorted(right)))
        if new == old:
            break
    return sorted(left), sorted(right)


def cluster_variables(
    X: np.ndarray,
    *,
    max_second_eigenvalue: float = 1.0,
    max_clusters: int | None = None,
    quality: str = "balanced",
    feature_names: list[str] | np.ndarray | None = None,
    backend: str = "auto",
) -> ClusterModel:
    """Create a divisive variable clustering model from a numeric matrix."""
    if quality not in {"fast", "balanced", "exact"}:
        raise ValueError("quality must be 'fast', 'balanced', or 'exact'.")
    corr, decision = correlation_matrix(X, backend=backend)
    n_features = corr.shape[0]
    names = (
        [str(value) for value in feature_names]
        if feature_names is not None
        else [f"x{i}" for i in range(n_features)]
    )
    if n_features == 0:
        return ClusterModel(
            [], corr, pd.DataFrame(), pd.DataFrame(),
            backend=decision.actual,
            device=decision.device,
            backend_reason=decision.reason,
        )

    clusters: list[list[int]] = [list(range(n_features))]
    while True:
        candidates: list[tuple[float, int]] = []
        for idx, cluster in enumerate(clusters):
            if len(cluster) <= 1:
                continue
            vals, _ = _eigendecomposition(corr[np.ix_(cluster, cluster)])
            candidates.append((float(vals[1]), idx))
        if not candidates:
            break
        second, split_idx = max(candidates)
        if second <= max_second_eigenvalue:
            break
        if max_clusters is not None and len(clusters) >= max_clusters:
            break
        source = clusters.pop(split_idx)
        left, right = _initial_split(corr, source)
        left, right = _refine_split(corr, left, right, quality=quality)
        clusters.insert(split_idx, left)
        clusters.append(right)

    cluster_components: list[tuple[np.ndarray, float]] = [
        _leading_component(corr, cluster) for cluster in clusters
    ]
    rows: list[dict[str, Any]] = []
    for cluster_id, cluster in enumerate(clusters):
        vector, variance = cluster_components[cluster_id]
        sub = corr[np.ix_(cluster, cluster)]
        sigma = np.sqrt(max(float(vector.T @ sub @ vector), _EPS))
        for local_idx, feature in enumerate(cluster):
            own_cov = float(corr[feature, cluster] @ vector)
            rs_own = (own_cov / sigma) ** 2
            competitors = []
            for other_id, other in enumerate(clusters):
                if other_id == cluster_id:
                    continue
                other_vector, _ = cluster_components[other_id]
                other_sub = corr[np.ix_(other, other)]
                other_sigma = np.sqrt(
                    max(float(other_vector.T @ other_sub @ other_vector), _EPS)
                )
                covariance = float(corr[feature, other] @ other_vector)
                competitors.append((covariance / other_sigma) ** 2)
            rs_nearest = max(competitors) if competitors else 0.0
            ratio = (1.0 - rs_own) / max(1.0 - rs_nearest, _EPS)
            rows.append(
                {
                    "feature_index": feature,
                    "feature": names[feature],
                    "cluster": cluster_id,
                    "rs_own": float(np.clip(rs_own, 0.0, 1.0)),
                    "rs_nearest": float(np.clip(rs_nearest, 0.0, 1.0)),
                    "rs_ratio": float(max(ratio, 0.0)),
                    "component_loading": float(vector[local_idx] * np.sqrt(max(variance, 0.0))),
                }
            )

    cluster_rows = []
    for cluster_id, cluster in enumerate(clusters):
        vals, _ = _eigendecomposition(corr[np.ix_(cluster, cluster)])
        cluster_rows.append(
            {
                "cluster": cluster_id,
                "n_features": len(cluster),
                "eigenvalue_1": float(vals[0]),
                "eigenvalue_2": float(vals[1]),
                "variance_proportion": float(vals[0] / max(len(cluster), 1)),
            }
        )
    return ClusterModel(
        clusters=clusters,
        correlation=corr,
        feature_table=pd.DataFrame(rows).sort_values("feature_index").reset_index(drop=True),
        cluster_table=pd.DataFrame(cluster_rows),
        backend=decision.actual,
        device=decision.device,
        backend_reason=decision.reason,
    )
