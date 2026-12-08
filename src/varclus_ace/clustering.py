"""Numerical variable-clustering core used by :class:`VarClusACE`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import eigh as scipy_eigh

from ._backend import BackendDecision, correlation_matrix

_EPS = np.finfo(np.float64).eps


@dataclass
class ClusterModel:
    """Divisive clustering of one numeric matrix.

    ``correlation`` is the correlation matrix for ``matrix="correlation"`` and the
    population covariance for ``matrix="covariance"``. ``score_coefficients`` has
    shape ``(n_features, n_clusters)`` in that same column order.
    """

    clusters: list[list[int]]
    correlation: np.ndarray
    feature_table: pd.DataFrame
    cluster_table: pd.DataFrame
    backend: str = "python"
    device: str | None = None
    backend_reason: str | None = None
    component: str = "principal"
    matrix: str = "correlation"
    means: np.ndarray | None = None
    scales: np.ndarray | None = None
    score_coefficients: np.ndarray | None = None
    max_second_eigenvalue: float | None = None
    proportion: float | None = None

    def score_observations(self, X: np.ndarray) -> np.ndarray:
        """Score rows with the fitted cluster-component coefficients.

        Correlation models standardize each column with the training mean and
        population standard deviation. Covariance models only center. The result
        has one column per cluster, in cluster-id order.
        """
        if self.means is None or self.scales is None or self.score_coefficients is None:
            raise RuntimeError("This cluster model has no scoring coefficients.")
        values = np.asarray(X, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("X must be two-dimensional.")
        if values.shape[1] != self.means.shape[0]:
            raise ValueError(
                f"X has {values.shape[1]} columns; expected {self.means.shape[0]}."
            )
        if values.size and not np.isfinite(values).all():
            raise ValueError("Scoring requires finite values.")
        centered = values - self.means
        transformed = centered / self.scales
        return transformed @ self.score_coefficients


class _SpectralWorkspace:
    """Bounded cache for repeated leading-eigenpair work during refinement."""

    def __init__(self, corr: np.ndarray, *, max_entries: int = 1024) -> None:
        self.corr = corr
        self.max_entries = max_entries
        self._leading_cache: dict[tuple[int, ...], tuple[np.ndarray, float]] = {}
        self._top_two_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}

    def _trim(self) -> None:
        if len(self._leading_cache) + len(self._top_two_cache) >= self.max_entries:
            self._leading_cache.clear()
            self._top_two_cache.clear()

    def leading(self, cluster: list[int]) -> tuple[np.ndarray, float]:
        if len(cluster) == 1:
            return np.asarray([1.0]), float(self.corr[cluster[0], cluster[0]])
        key = tuple(cluster)
        cached = self._leading_cache.get(key)
        if cached is not None:
            return cached
        top_two = self._top_two_cache.get(key)
        if top_two is not None:
            vals, vecs = top_two
            result = (vecs[:, 0], float(vals[0]))
            self._leading_cache[key] = result
            return result
        sub = self.corr[np.ix_(cluster, cluster)]
        n = sub.shape[0]
        vals, vecs = scipy_eigh(
            sub,
            subset_by_index=[n - 1, n - 1],
            driver="evr",
            check_finite=False,
        )
        result = (vecs[:, 0], float(vals[0]))
        self._trim()
        self._leading_cache[key] = result
        return result

    def top_two(self, cluster: list[int]) -> tuple[np.ndarray, np.ndarray]:
        if len(cluster) == 1:
            value = float(self.corr[cluster[0], cluster[0]])
            return np.asarray([value, 0.0]), np.asarray([[1.0, 0.0]])
        key = tuple(cluster)
        cached = self._top_two_cache.get(key)
        if cached is not None:
            return cached
        sub = self.corr[np.ix_(cluster, cluster)]
        n = sub.shape[0]
        vals, vecs = scipy_eigh(
            sub,
            subset_by_index=[n - 2, n - 1],
            driver="evr",
            check_finite=False,
        )
        vals = vals[::-1].copy()
        vecs = vecs[:, ::-1].copy()
        result = (vals, vecs)
        self._trim()
        self._top_two_cache[key] = result
        self._leading_cache[key] = (vecs[:, 0], float(vals[0]))
        return result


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
        diagonal = float(sub_corr[0, 0])
        return np.asarray([diagonal, 0.0]), np.asarray([[1.0, 0.0]])
    n = sub_corr.shape[0]
    vals, vecs = scipy_eigh(
        sub_corr,
        subset_by_index=[n - 2, n - 1],
        driver="evr",
        check_finite=False,
    )
    return vals[::-1].copy(), vecs[:, ::-1].copy()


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


def _initial_split(
    corr: np.ndarray,
    cluster: list[int],
    spectral: _SpectralWorkspace,
) -> tuple[list[int], list[int]]:
    sub = corr[np.ix_(cluster, cluster)]
    _, vectors = spectral.top_two(cluster)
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


def _centroid_component(matrix: np.ndarray, cluster: list[int]) -> tuple[np.ndarray, float]:
    """Unit vector of equal weights, and the variance it explains."""
    width = len(cluster)
    vector = np.full(width, 1.0 / np.sqrt(width), dtype=np.float64)
    if width == 1:
        return vector, float(matrix[cluster[0], cluster[0]])
    sub = matrix[np.ix_(cluster, cluster)]
    return vector, float(vector @ sub @ vector)


def _leading_component(
    corr: np.ndarray,
    cluster: list[int],
    spectral: _SpectralWorkspace | None = None,
) -> tuple[np.ndarray, float]:
    workspace = spectral if spectral is not None else _SpectralWorkspace(corr)
    return workspace.leading(cluster)


def _cluster_component(
    matrix: np.ndarray,
    cluster: list[int],
    component: str,
    spectral: _SpectralWorkspace | None = None,
) -> tuple[np.ndarray, float]:
    if component == "centroid":
        return _centroid_component(matrix, cluster)
    return _leading_component(matrix, cluster, spectral)


def _objective(
    corr: np.ndarray,
    left: list[int],
    right: list[int],
    spectral: _SpectralWorkspace,
    component: str = "principal",
) -> float:
    total = 0.0
    for cluster in (left, right):
        if cluster:
            if component == "centroid":
                total += _centroid_component(corr, cluster)[1]
            else:
                total += spectral.leading(cluster)[1]
    return total


def _refine_split(
    corr: np.ndarray,
    left: list[int],
    right: list[int],
    *,
    quality: str,
    spectral: _SpectralWorkspace,
    component: str = "principal",
    max_iter: int = 30,
) -> tuple[list[int], list[int]]:
    all_features = np.asarray(left + right, dtype=np.int64)
    iteration_limit = min(
        max_iter,
        4 if quality == "fast" else 10 if quality == "balanced" else max_iter,
    )
    for _ in range(iteration_limit):
        old = (tuple(sorted(left)), tuple(sorted(right)))
        if component == "centroid":
            left_vector, left_variance = _centroid_component(corr, left)
            right_vector, right_variance = _centroid_component(corr, right)
        else:
            left_vector, left_variance = spectral.leading(left)
            right_vector, right_variance = spectral.leading(right)
        left_cov = corr[np.ix_(all_features, np.asarray(left, dtype=np.int64))] @ left_vector
        right_cov = corr[np.ix_(all_features, np.asarray(right, dtype=np.int64))] @ right_vector
        left_scores = (left_cov * left_cov) / max(left_variance, _EPS)
        right_scores = (right_cov * right_cov) / max(right_variance, _EPS)
        goes_left = left_scores >= right_scores
        proposed_left = all_features[goes_left].tolist()
        proposed_right = all_features[~goes_left].tolist()
        if proposed_left and proposed_right:
            left, right = proposed_left, proposed_right
        if quality in {"balanced", "exact"}:
            current = _objective(corr, left, right, spectral, component)
            ambiguity = all_features[np.argsort(np.abs(left_scores - right_scores))].tolist()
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
                    candidate = _objective(
                        corr, candidate_left, candidate_right, spectral, component
                    )
                    if candidate > current + 1e-10:
                        left, right, current = candidate_left, candidate_right, candidate
                        improved = True
        new = (tuple(sorted(left)), tuple(sorted(right)))
        if new == old:
            break
    return sorted(left), sorted(right)


def _training_location(
    values: np.ndarray,
    *,
    standardize: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n_features = values.shape[1]
    if n_features == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    means = np.asarray(values.mean(axis=0), dtype=np.float64).copy()
    if not standardize:
        return means, np.ones(n_features, dtype=np.float64)
    centered = values - means
    scales = np.sqrt(np.mean(centered * centered, axis=0))
    scales = np.where(scales > _EPS, scales, 1.0).astype(np.float64, copy=True)
    return means, scales


def _population_covariance(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if values.ndim != 2:
        raise ValueError("X must be two-dimensional.")
    if values.size and not np.isfinite(values).all():
        raise ValueError("Covariance requires finite values.")
    if values.shape[1] == 0:
        empty = np.empty(0, dtype=np.float64)
        return np.empty((0, 0), dtype=np.float64), empty, empty
    means, scales = _training_location(values, standardize=False)
    centered = values - means
    cov = centered.T @ centered / max(values.shape[0], 1)
    cov = (cov + cov.T) * 0.5
    return cov, means, scales


def _resolve_split_controls(
    *,
    component: str,
    matrix: str,
    max_second_eigenvalue: float | None,
    proportion: float | None,
    max_clusters: int | None,
    average_variance: float,
) -> tuple[bool, float | None, bool, float | None]:
    """Resolve the second-eigenvalue limit and the explained-variance floor.

    The historical principal-correlation call keeps threshold 1 even when
    ``max_clusters`` is set, so the frozen default path stays put.
    """
    if component == "centroid" and max_second_eigenvalue is not None:
        raise ValueError(
            "component='centroid' cannot be combined with max_second_eigenvalue. "
            "Use proportion."
        )

    resolved_proportion = None if proportion is None else float(proportion)
    if resolved_proportion is not None:
        if not np.isfinite(resolved_proportion) or resolved_proportion <= 0.0:
            raise ValueError("proportion must be positive.")
        if resolved_proportion > 1.0:
            resolved_proportion = resolved_proportion / 100.0

    if component == "centroid":
        if resolved_proportion is None:
            resolved_proportion = 1.0 if max_clusters is not None else 0.75
        return False, None, True, resolved_proportion

    maxeigen_active = False
    maxeigen_value: float | None = None
    if max_second_eigenvalue is None:
        if resolved_proportion is None:
            maxeigen_active = True
            maxeigen_value = (
                float(average_variance) if matrix == "covariance" else 1.0
            )
    else:
        maxeigen_value = float(max_second_eigenvalue)
        if not np.isfinite(maxeigen_value) or maxeigen_value < 0.0:
            raise ValueError("max_second_eigenvalue must be non-negative.")
        maxeigen_active = True

    proportion_active = resolved_proportion is not None
    if not maxeigen_active and not proportion_active:
        raise ValueError("No split criterion is active.")
    return maxeigen_active, maxeigen_value, proportion_active, resolved_proportion


def _explained_proportion(
    matrix: np.ndarray,
    cluster: list[int],
    vals: np.ndarray,
    component: str,
) -> float:
    sub = matrix[np.ix_(cluster, cluster)]
    if component == "centroid":
        explained = _centroid_component(matrix, cluster)[1]
    else:
        explained = float(vals[0])
    total = float(np.trace(sub))
    if total <= _EPS:
        return 0.0
    return float(explained / total)


def _squared_correlation(
    matrix: np.ndarray,
    feature: int,
    members: list[int],
    vector: np.ndarray,
) -> float:
    if not members:
        return 0.0
    covariance = float(matrix[feature, members] @ vector)
    component_variance = float(vector @ matrix[np.ix_(members, members)] @ vector)
    variable_variance = float(matrix[feature, feature])
    if variable_variance <= _EPS or component_variance <= _EPS:
        return 0.0
    if abs(variable_variance - 1.0) <= 1e-15:
        sigma = np.sqrt(max(component_variance, _EPS))
        value = (covariance / sigma) ** 2
    else:
        value = (covariance * covariance) / (variable_variance * component_variance)
    return float(np.clip(value, 0.0, 1.0))


def cluster_variables(
    X: np.ndarray,
    *,
    max_second_eigenvalue: float | None = None,
    max_clusters: int | None = None,
    quality: str = "balanced",
    feature_names: list[str] | np.ndarray | None = None,
    backend: str = "auto",
    component: str = "principal",
    matrix: str = "correlation",
    proportion: float | None = None,
) -> ClusterModel:
    """Cluster columns of a numeric matrix.

    The default call is principal-component clustering of the population
    correlation, stopping at a second eigenvalue of 1. ``component='centroid'``
    uses the normalized vector of ones. ``matrix='covariance'`` skips scaling
    and uses the same ``/n`` product as the correlation. ``proportion`` is an
    explained-variance floor. A value above 1 is read as a percentage.
    Observation scores come from :meth:`ClusterModel.score_observations`
    and do not replace column selection.
    """
    if quality not in {"fast", "balanced", "exact"}:
        raise ValueError("quality must be 'fast', 'balanced', or 'exact'.")
    if component not in {"principal", "centroid"}:
        raise ValueError("component must be 'principal' or 'centroid'.")
    if matrix not in {"correlation", "covariance"}:
        raise ValueError("matrix must be 'correlation' or 'covariance'.")
    if backend not in {"auto", "python", "rust", "gpu"}:
        raise ValueError("backend must be 'auto', 'python', 'rust', or 'gpu'.")

    values = np.asarray(X, dtype=np.float64)
    if matrix == "covariance":
        if backend in {"rust", "gpu"}:
            raise ValueError(
                "matrix='covariance' is computed by the Python reference; "
                "native kernels only build standardized correlations."
            )
        corr, means, scales = _population_covariance(values)
        decision = BackendDecision(
            backend,
            "python",
            reason="covariance uses the Python reference",
        )
    else:
        corr, decision = correlation_matrix(values, backend=backend)
        means, scales = _training_location(values, standardize=True)
    spectral = _SpectralWorkspace(corr)
    n_features = corr.shape[0]
    names = (
        [str(value) for value in feature_names]
        if feature_names is not None
        else [f"x{i}" for i in range(n_features)]
    )
    average_variance = float(np.mean(np.diag(corr))) if n_features else 0.0
    (
        maxeigen_active,
        resolved_maxeigen,
        proportion_active,
        resolved_proportion,
    ) = _resolve_split_controls(
        component=component,
        matrix=matrix,
        max_second_eigenvalue=max_second_eigenvalue,
        proportion=proportion,
        max_clusters=max_clusters,
        average_variance=average_variance,
    )
    legacy_tables = component == "principal" and matrix == "correlation"

    def _finish(clusters: list[list[int]]) -> ClusterModel:
        return _assemble_model(
            clusters,
            corr,
            names,
            component=component,
            matrix=matrix,
            legacy_tables=legacy_tables,
            means=means,
            scales=scales,
            decision_actual=decision.actual,
            decision_device=decision.device,
            decision_reason=decision.reason,
            max_second_eigenvalue=resolved_maxeigen if maxeigen_active else None,
            proportion=resolved_proportion if proportion_active else None,
            spectral=spectral,
        )

    if n_features == 0:
        return _finish([])

    clusters: list[list[int]] = [list(range(n_features))]
    while True:
        if max_clusters is not None and len(clusters) >= max_clusters:
            break
        eig_candidates: list[tuple[float, int]] = []
        prop_candidates: list[tuple[float, int]] = []
        for idx, cluster in enumerate(clusters):
            if len(cluster) <= 1:
                continue
            vals, _ = spectral.top_two(cluster)
            second = float(vals[1])
            if maxeigen_active and second > resolved_maxeigen:
                eig_candidates.append((second, idx))
            if proportion_active:
                explained = _explained_proportion(corr, cluster, vals, component)
                if explained < resolved_proportion:
                    prop_candidates.append((explained, idx))
        if maxeigen_active and eig_candidates:
            _, split_idx = max(eig_candidates)
        elif proportion_active and prop_candidates:
            _, split_idx = min(prop_candidates)
        else:
            break
        source = clusters.pop(split_idx)
        left, right = _initial_split(corr, source, spectral)
        left, right = _refine_split(
            corr,
            left,
            right,
            quality=quality,
            spectral=spectral,
            component=component,
        )
        clusters.insert(split_idx, left)
        clusters.append(right)

    return _finish(clusters)


def _assemble_model(
    clusters: list[list[int]],
    corr: np.ndarray,
    names: list[str],
    *,
    component: str,
    matrix: str,
    legacy_tables: bool,
    means: np.ndarray,
    scales: np.ndarray,
    decision_actual: str,
    decision_device: str | None,
    decision_reason: str | None,
    max_second_eigenvalue: float | None,
    proportion: float | None,
    spectral: _SpectralWorkspace,
) -> ClusterModel:
    n_features = corr.shape[0]
    coefficients = np.zeros((n_features, len(clusters)), dtype=np.float64)
    if legacy_tables:
        rows, cluster_rows = _legacy_principal_correlation_tables(
            clusters, corr, names, coefficients, spectral
        )
    else:
        rows, cluster_rows = _component_tables(
            clusters, corr, names, component, coefficients
        )
    feature_table = (
        pd.DataFrame(rows).sort_values("feature_index").reset_index(drop=True)
        if rows
        else pd.DataFrame()
    )
    return ClusterModel(
        clusters=clusters,
        correlation=corr,
        feature_table=feature_table,
        cluster_table=pd.DataFrame(cluster_rows),
        backend=decision_actual,
        device=decision_device,
        backend_reason=decision_reason,
        component=component,
        matrix=matrix,
        means=means,
        scales=scales,
        score_coefficients=coefficients,
        max_second_eigenvalue=max_second_eigenvalue,
        proportion=proportion,
    )


def _legacy_principal_correlation_tables(
    clusters: list[list[int]],
    corr: np.ndarray,
    names: list[str],
    coefficients: np.ndarray,
    spectral: _SpectralWorkspace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cluster_components: list[tuple[np.ndarray, float]] = [
        spectral.leading(cluster) for cluster in clusters
    ]
    cluster_sigmas = [
        np.sqrt(max(variance, _EPS)) for _, variance in cluster_components
    ]
    rows: list[dict[str, Any]] = []
    for cluster_id, cluster in enumerate(clusters):
        vector, variance = cluster_components[cluster_id]
        sigma = cluster_sigmas[cluster_id]
        for local_idx, feature in enumerate(cluster):
            coefficients[feature, cluster_id] = float(vector[local_idx])
            own_cov = float(corr[feature, cluster] @ vector)
            rs_own = (own_cov / sigma) ** 2
            competitors = []
            for other_id, other in enumerate(clusters):
                if other_id == cluster_id:
                    continue
                other_vector, _ = cluster_components[other_id]
                covariance = float(corr[feature, other] @ other_vector)
                competitors.append((covariance / cluster_sigmas[other_id]) ** 2)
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
                    "component_loading": float(
                        vector[local_idx] * np.sqrt(max(variance, 0.0))
                    ),
                }
            )

    cluster_rows = []
    for cluster_id, cluster in enumerate(clusters):
        vals, _ = spectral.top_two(cluster)
        cluster_rows.append(
            {
                "cluster": cluster_id,
                "n_features": len(cluster),
                "eigenvalue_1": float(vals[0]),
                "eigenvalue_2": float(vals[1]),
                "variance_proportion": float(vals[0] / max(len(cluster), 1)),
            }
        )
    return rows, cluster_rows


def _component_tables(
    clusters: list[list[int]],
    matrix: np.ndarray,
    names: list[str],
    component: str,
    coefficients: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    components = [
        _cluster_component(matrix, cluster, component) for cluster in clusters
    ]
    rows: list[dict[str, Any]] = []
    for cluster_id, cluster in enumerate(clusters):
        vector, variance = components[cluster_id]
        for local_idx, feature in enumerate(cluster):
            coefficients[feature, cluster_id] = float(vector[local_idx])
            rs_own = _squared_correlation(matrix, feature, cluster, vector)
            competitors = []
            for other_id, other in enumerate(clusters):
                if other_id == cluster_id:
                    continue
                other_vector, _ = components[other_id]
                competitors.append(
                    _squared_correlation(matrix, feature, other, other_vector)
                )
            rs_nearest = max(competitors) if competitors else 0.0
            ratio = (1.0 - rs_own) / max(1.0 - rs_nearest, _EPS)
            rows.append(
                {
                    "feature_index": feature,
                    "feature": names[feature],
                    "cluster": cluster_id,
                    "rs_own": rs_own,
                    "rs_nearest": float(np.clip(rs_nearest, 0.0, 1.0)),
                    "rs_ratio": float(max(ratio, 0.0)),
                    "component_loading": float(
                        vector[local_idx] * np.sqrt(max(variance, 0.0))
                    ),
                }
            )

    cluster_rows = []
    for cluster_id, cluster in enumerate(clusters):
        vals, _ = _eigendecomposition(matrix[np.ix_(cluster, cluster)])
        cluster_rows.append(
            {
                "cluster": cluster_id,
                "n_features": len(cluster),
                "eigenvalue_1": float(vals[0]),
                "eigenvalue_2": float(vals[1]),
                "variance_proportion": _explained_proportion(
                    matrix, cluster, vals, component
                ),
            }
        )
    return rows, cluster_rows
