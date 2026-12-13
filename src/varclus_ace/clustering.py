"""Numerical variable-clustering core used by :class:`VarClusACE`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._backend import BackendDecision, correlation_matrix

try:
    from . import _native
except ImportError:
    _native = None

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
    partition_backend: str = "python"
    component: str = "principal"
    matrix: str = "correlation"
    means: np.ndarray | None = None
    scales: np.ndarray | None = None
    score_coefficients: np.ndarray | None = None
    max_second_eigenvalue: float | None = None
    proportion: float | None = None
    intercluster_correlation: np.ndarray | None = None
    structure_summary: dict[str, float] | None = None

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


@dataclass
class _ClusterFactors:
    """Submatrix of one ordered cluster, formed once, and its lazy eigenpair.

    ``top_values`` and ``top_vectors`` follow ``_eigendecomposition``. The
    dominant vector and value follow ``_leading_component`` (``argmax`` on the
    same ``eigh`` result). Both extractions stay on that single decomposition.
    """

    sub: np.ndarray
    trace: float
    centroid_vector: np.ndarray
    centroid_quad: float
    top_values: np.ndarray | None = None
    top_vectors: np.ndarray | None = None
    dominant_vector: np.ndarray | None = None
    dominant_value: float | None = None
    dominant_quad: float | None = None


def _take_submatrix(matrix: np.ndarray, cluster: list[int]) -> np.ndarray:
    if len(cluster) == 1:
        value = float(matrix[cluster[0], cluster[0]])
        return np.array([[value]], dtype=np.float64)
    return matrix[np.ix_(cluster, cluster)]


def _centroid_from_submatrix(sub: np.ndarray) -> tuple[np.ndarray, float]:
    width = sub.shape[0]
    vector = np.full(width, 1.0 / np.sqrt(width), dtype=np.float64)
    if width == 1:
        return vector, float(sub[0, 0])
    return vector, float(vector @ sub @ vector)


def _cluster_factors(
    matrix: np.ndarray,
    cluster: list[int],
    cache: dict[tuple[int, ...], _ClusterFactors] | None,
) -> _ClusterFactors:
    key = tuple(cluster)
    if cache is not None and key in cache:
        return cache[key]
    sub = _take_submatrix(matrix, cluster)
    centroid_vector, centroid_quad = _centroid_from_submatrix(sub)
    factors = _ClusterFactors(
        sub=sub,
        trace=float(np.trace(sub)),
        centroid_vector=centroid_vector,
        centroid_quad=centroid_quad,
    )
    if cache is not None:
        cache[key] = factors
    return factors


def _eigen_from_submatrix(
    sub: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Top-two eigenpairs plus the argmax dominant pair, from one ``eigh``."""
    if sub.shape[0] == 1:
        value = float(sub[0, 0])
        return (
            np.asarray([value, 0.0]),
            np.asarray([[1.0, 0.0]]),
            np.asarray([1.0]),
            value,
        )
    values, vectors = np.linalg.eigh(sub)
    order = np.argsort(values)[::-1]
    ordered_values = values[order]
    ordered_vectors = vectors[:, order]
    if ordered_values.size == 1:
        ordered_values = np.append(ordered_values, 0.0)
        ordered_vectors = np.column_stack(
            [ordered_vectors, np.zeros(ordered_vectors.shape[0])]
        )
    index = int(np.argmax(values))
    return (
        ordered_values[:2],
        ordered_vectors[:, :2],
        vectors[:, index],
        float(values[index]),
    )


def _ensure_eigen(factors: _ClusterFactors) -> _ClusterFactors:
    if factors.top_values is not None:
        return factors
    top_values, top_vectors, dominant_vector, dominant_value = _eigen_from_submatrix(
        factors.sub
    )
    factors.top_values = top_values
    factors.top_vectors = top_vectors
    factors.dominant_vector = dominant_vector
    factors.dominant_value = dominant_value
    factors.dominant_quad = float(dominant_vector.T @ factors.sub @ dominant_vector)
    return factors


def _eigendecomposition(sub_corr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, vectors, _, _ = _eigen_from_submatrix(sub_corr)
    return values, vectors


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
    cache: dict[tuple[int, ...], _ClusterFactors] | None = None,
) -> tuple[list[int], list[int]]:
    factors = _ensure_eigen(_cluster_factors(corr, cluster, cache))
    sub = factors.sub
    rotated = _quartimax_two(factors.top_vectors)
    c1 = np.abs(_component_correlations(sub, rotated[:, 0]))
    c2 = np.abs(_component_correlations(sub, rotated[:, 1]))
    pairs = list(zip(cluster, c1, c2, strict=True))
    left = [feature for feature, first, second in pairs if first >= second]
    right = [feature for feature, first, second in pairs if first < second]
    if not left or not right:
        order = np.argsort(c1 - c2)
        midpoint = max(1, len(order) // 2)
        right = [cluster[int(i)] for i in order[:midpoint]]
        left = [cluster[int(i)] for i in order[midpoint:]]
    return left, right


def _leading_component(
    matrix: np.ndarray,
    cluster: list[int],
    cache: dict[tuple[int, ...], _ClusterFactors] | None = None,
) -> tuple[np.ndarray, float]:
    factors = _ensure_eigen(_cluster_factors(matrix, cluster, cache))
    return factors.dominant_vector, float(factors.dominant_value)


def _centroid_component(
    matrix: np.ndarray,
    cluster: list[int],
    cache: dict[tuple[int, ...], _ClusterFactors] | None = None,
) -> tuple[np.ndarray, float]:
    """Unit vector of equal weights, and the variance it explains."""
    factors = _cluster_factors(matrix, cluster, cache)
    return factors.centroid_vector, factors.centroid_quad


def _cluster_component(
    matrix: np.ndarray,
    cluster: list[int],
    component: str,
    cache: dict[tuple[int, ...], _ClusterFactors] | None = None,
) -> tuple[np.ndarray, float]:
    if component == "centroid":
        return _centroid_component(matrix, cluster, cache)
    return _leading_component(matrix, cluster, cache)


# A local move is kept only when reference J rises by more than this amount.
_MOVE_TOLERANCE = 1e-10
# Lets a rank-one upper bound that rounds a few ulps low still reach eigh.
_TRIAL_BOUND_SLACK = 1e-9


def _objective(
    matrix: np.ndarray,
    left: list[int],
    right: list[int],
    component: str = "principal",
    cache: dict[tuple[int, ...], _ClusterFactors] | None = None,
) -> float:
    """Reference objective, the sum of the two cluster components.

    For the principal component the term is the leading eigenvalue from
    ``eigh``. Trial moves do not call this. Centroid trials do: that
    component is the exact quadratic form and has no decomposition.
    """
    total = 0.0
    for cluster in (left, right):
        if cluster:
            total += _cluster_component(matrix, cluster, component, cache)[1]
    return total


def _rank_one_removal_upper(factors: _ClusterFactors, position: int) -> float:
    """Upper bound on λ1 after deleting one variable.

    The spike ``λ2 I + (λ1-λ2) v vᵀ`` matches the leading eigenpair. Deleting
    coordinate ``position`` leaves dominant eigenvalue ``λ1 - (λ1-λ2) v_i²``.
    Every other direction of the true matrix is at most λ2, so this is also
    an upper bound on the principal submatrix.
    """
    lam1 = float(factors.dominant_value)
    lam2 = float(factors.top_values[1])
    component = float(factors.dominant_vector[position])
    weight = component * component
    if weight > 1.0:
        weight = 1.0
    bound = lam1 - (lam1 - lam2) * weight
    scale = max(1.0, abs(lam1), abs(lam2))
    return bound + scale * 1e-12


def _rank_one_border_upper(
    lam1: float,
    lam2: float,
    diagonal: float,
    border: np.ndarray,
    vector: np.ndarray,
) -> float:
    """Upper bound on λ1 after bordering a cluster with one variable.

    The same spike matches the leading eigenpair and dominates the block.
    Bordering it is a rank-one secular equation. The largest root is at
    least the true bordered eigenvalue. With no mass orthogonal to ``v``
    the root is the 2×2 formula; otherwise Newton solves the two-pole
    equation from the safe side.
    """
    alpha = float(np.dot(vector, border))
    border_sq = float(np.dot(border, border))
    if border_sq < 0.0:
        border_sq = 0.0
    alpha2 = alpha * alpha
    if alpha2 > border_sq:
        alpha2 = border_sq
    beta2 = border_sq - alpha2
    gap = lam1 - diagonal
    hi = 0.5 * (lam1 + diagonal + float(np.sqrt(gap * gap + 4.0 * border_sq)))
    scale = max(1.0, abs(hi), abs(lam1), abs(diagonal))
    nudge = scale * 1e-12
    if beta2 <= 1e-18 * max(1.0, border_sq) or lam1 - lam2 <= scale * 1e-14:
        return hi + nudge

    def excess(lam: float) -> float:
        value = lam - diagonal
        if alpha2 > 0.0:
            value -= alpha2 / (lam - lam1)
        if beta2 > 0.0:
            value -= beta2 / (lam - lam2)
        return value

    probe = lam1 + nudge
    if probe >= hi:
        return hi + nudge
    if excess(probe) >= 0.0:
        return probe + nudge
    lo = probe
    for _ in range(8):
        if excess(hi) >= 0.0:
            break
        hi += max(nudge, (hi - lam1) * 0.5 + nudge)
    for _ in range(24):
        if hi - lo <= nudge:
            break
        deriv = 1.0
        if alpha2 > 0.0:
            gap1 = hi - lam1
            deriv += alpha2 / (gap1 * gap1)
        if beta2 > 0.0:
            gap2 = hi - lam2
            deriv += beta2 / (gap2 * gap2)
        newton = hi - excess(hi) / deriv
        if lo < newton < hi and excess(newton) >= 0.0:
            hi = newton
            continue
        if lo < newton < hi:
            lo = newton
        mid = 0.5 * (lo + hi)
        if excess(mid) >= 0.0:
            hi = mid
        else:
            lo = mid
    return hi + nudge


def _trial_principal_objective(
    matrix: np.ndarray,
    left: list[int],
    right: list[int],
    feature: int,
    cache: dict[tuple[int, ...], _ClusterFactors] | None,
) -> float:
    """Rank-one upper bound on J after moving ``feature`` across the split."""
    if feature in left:
        donor, receiver = left, right
    else:
        donor, receiver = right, left
    donor_factors = _ensure_eigen(_cluster_factors(matrix, donor, cache))
    receiver_factors = _ensure_eigen(_cluster_factors(matrix, receiver, cache))
    removed = _rank_one_removal_upper(donor_factors, donor.index(feature))
    border = np.asarray(matrix[receiver, feature], dtype=np.float64).reshape(-1)
    vector = np.asarray(receiver_factors.dominant_vector, dtype=np.float64).reshape(-1)
    added = _rank_one_border_upper(
        float(receiver_factors.dominant_value),
        float(receiver_factors.top_values[1]),
        float(matrix[feature, feature]),
        border,
        vector,
    )
    return removed + added


def _score_component(
    matrix: np.ndarray,
    cluster: list[int],
    component: str,
    cache: dict[tuple[int, ...], _ClusterFactors] | None,
) -> tuple[np.ndarray, float]:
    """Component vector and ``vᵀ S v`` used as the R² denominator."""
    factors = _cluster_factors(matrix, cluster, cache)
    if component == "centroid":
        return factors.centroid_vector, factors.centroid_quad
    factors = _ensure_eigen(factors)
    return factors.dominant_vector, float(factors.dominant_quad)


def _refine_split(
    corr: np.ndarray,
    left: list[int],
    right: list[int],
    *,
    quality: str,
    component: str = "principal",
    max_iter: int = 30,
    cache: dict[tuple[int, ...], _ClusterFactors] | None = None,
) -> tuple[list[int], list[int]]:
    all_features = left + right
    for _ in range(max_iter):
        old = (tuple(sorted(left)), tuple(sorted(right)))
        left_vector, left_quad = _score_component(corr, left, component, cache)
        right_vector, right_quad = _score_component(corr, right, component, cache)
        left_scale = max(left_quad, _EPS)
        right_scale = max(right_quad, _EPS)

        left_scores: dict[int, float] = {}
        right_scores: dict[int, float] = {}
        for feature in all_features:
            corr_left = corr[np.ix_([feature], left)].ravel()
            left_scores[feature] = float(corr_left @ left_vector) ** 2 / left_scale
            corr_right = corr[np.ix_([feature], right)].ravel()
            right_scores[feature] = (
                float(corr_right @ right_vector) ** 2 / right_scale
            )

        proposed_left = [f for f in all_features if left_scores[f] >= right_scores[f]]
        proposed_right = [f for f in all_features if left_scores[f] < right_scores[f]]
        if proposed_left and proposed_right:
            left, right = proposed_left, proposed_right

        if quality in {"balanced", "exact"}:
            current = _objective(corr, left, right, component, cache)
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
                    if component == "principal":
                        estimate = _trial_principal_objective(
                            corr, left, right, feature, cache
                        )
                        if estimate + _TRIAL_BOUND_SLACK <= current + _MOVE_TOLERANCE:
                            continue
                    candidate = _objective(
                        corr, candidate_left, candidate_right, component, cache
                    )
                    if candidate > current + _MOVE_TOLERANCE:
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
    ``max_clusters`` is set. Setting ``max_clusters`` does not turn that
    threshold off, so the frozen default path stays put.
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

    second_eigenvalue_active = False
    second_eigenvalue_limit: float | None = None
    if max_second_eigenvalue is None:
        if resolved_proportion is None:
            second_eigenvalue_active = True
            second_eigenvalue_limit = (
                float(average_variance) if matrix == "covariance" else 1.0
            )
    else:
        second_eigenvalue_limit = float(max_second_eigenvalue)
        if not np.isfinite(second_eigenvalue_limit) or second_eigenvalue_limit < 0.0:
            raise ValueError("max_second_eigenvalue must be non-negative.")
        second_eigenvalue_active = True

    proportion_active = resolved_proportion is not None
    if not second_eigenvalue_active and not proportion_active:
        raise ValueError("No split criterion is active.")
    return second_eigenvalue_active, second_eigenvalue_limit, proportion_active, resolved_proportion


def _explained_proportion(
    factors: _ClusterFactors,
    component: str,
) -> float:
    if component == "centroid":
        explained = factors.centroid_quad
    else:
        _ensure_eigen(factors)
        explained = float(factors.top_values[0])
    if factors.trace <= _EPS:
        return 0.0
    return float(explained / factors.trace)


def _squared_correlation(
    matrix: np.ndarray,
    feature: int,
    members: list[int],
    vector: np.ndarray,
    component_variance: float,
) -> float:
    if not members:
        return 0.0
    covariance = float(matrix[feature, members] @ vector)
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
    explained-variance floor. A value above 1 is read as a
    percentage. Observation scores come from :meth:`ClusterModel.score_observations`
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

    n_features = corr.shape[0]
    names = (
        [str(value) for value in feature_names]
        if feature_names is not None
        else [f"x{i}" for i in range(n_features)]
    )
    average_variance = float(np.mean(np.diag(corr))) if n_features else 0.0
    (
        second_eigenvalue_active,
        resolved_second_eigenvalue,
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
    factor_cache: dict[tuple[int, ...], _ClusterFactors] = {}
    partition_backend = "python"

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
            partition_backend=partition_backend,
            max_second_eigenvalue=resolved_second_eigenvalue if second_eigenvalue_active else None,
            proportion=resolved_proportion if proportion_active else None,
            factor_cache=factor_cache,
        )

    if n_features == 0:
        return _finish([])

    if (
        backend != "python"
        and _native is not None
        and hasattr(_native, "cluster_partition_native")
    ):
        try:
            native_clusters = _native.cluster_partition_native(
                np.ascontiguousarray(corr, dtype=np.float64),
                (
                    float(resolved_second_eigenvalue)
                    if second_eigenvalue_active
                    else None
                ),
                (
                    float(resolved_proportion)
                    if proportion_active
                    else None
                ),
                max_clusters,
                quality,
                component,
            )
            clusters = [
                [int(feature) for feature in cluster]
                for cluster in native_clusters
            ]
            if clusters and all(clusters):
                partition_backend = "rust"
                return _finish(clusters)
        except Exception:
            pass

    clusters: list[list[int]] = [list(range(n_features))]
    while True:
        if max_clusters is not None and len(clusters) >= max_clusters:
            break
        eig_candidates: list[tuple[float, int]] = []
        prop_candidates: list[tuple[float, int]] = []
        for idx, cluster in enumerate(clusters):
            if len(cluster) <= 1:
                continue
            factors = _ensure_eigen(_cluster_factors(corr, cluster, factor_cache))
            second = float(factors.top_values[1])
            if second_eigenvalue_active and second > resolved_second_eigenvalue:
                eig_candidates.append((second, idx))
            if proportion_active:
                explained = _explained_proportion(factors, component)
                if explained < resolved_proportion:
                    prop_candidates.append((explained, idx))
        if second_eigenvalue_active and eig_candidates:
            _, split_idx = max(eig_candidates)
        elif proportion_active and prop_candidates:
            _, split_idx = min(prop_candidates)
        else:
            break
        source = clusters.pop(split_idx)
        left, right = _initial_split(corr, source, factor_cache)
        left, right = _refine_split(
            corr,
            left,
            right,
            quality=quality,
            component=component,
            cache=factor_cache,
        )
        clusters.insert(split_idx, left)
        clusters.append(right)

    return _finish(clusters)


def _cluster_separation_diagnostics(
    clusters: list[list[int]],
    matrix: np.ndarray,
    coefficients: np.ndarray,
    feature_table: pd.DataFrame,
    cluster_table: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, float]]:
    n_clusters = len(clusters)
    if n_clusters == 0:
        return np.empty((0, 0), dtype=np.float64), {
            "total_variation_explained": 0.0,
            "proportion_variation_explained": 0.0,
            "minimum_cluster_proportion_explained": 0.0,
            "maximum_second_eigenvalue": 0.0,
            "minimum_rs_own": 0.0,
            "maximum_one_minus_r2_ratio": 0.0,
            "mean_abs_within_cluster_correlation": 0.0,
            "mean_abs_between_cluster_correlation": 0.0,
            "mean_abs_intercluster_component_correlation": 0.0,
        }

    component_cov = coefficients.T @ matrix @ coefficients
    component_var = np.clip(np.diag(component_cov), _EPS, None)
    denom = np.sqrt(component_var[:, None] * component_var[None, :])
    intercluster = np.divide(
        component_cov,
        denom,
        out=np.zeros_like(component_cov),
        where=denom > _EPS,
    )
    intercluster = np.clip((intercluster + intercluster.T) * 0.5, -1.0, 1.0)
    np.fill_diagonal(intercluster, 1.0)

    within_values: list[float] = []
    between_values: list[float] = []
    cluster_of = np.full(matrix.shape[0], -1, dtype=np.int64)
    for cluster_id, cluster in enumerate(clusters):
        cluster_of[np.asarray(cluster, dtype=np.int64)] = cluster_id
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[1]):
            value = abs(float(matrix[i, j]))
            if cluster_of[i] == cluster_of[j]:
                within_values.append(value)
            else:
                between_values.append(value)

    offdiag = (
        np.abs(intercluster[np.triu_indices(n_clusters, 1)])
        if n_clusters > 1
        else np.empty(0, dtype=np.float64)
    )
    explained = (
        cluster_table["eigenvalue_1"].to_numpy(dtype=np.float64)
        if "eigenvalue_1" in cluster_table
        else np.zeros(n_clusters, dtype=np.float64)
    )
    trace = float(np.trace(matrix))
    summary = {
        "total_variation_explained": float(explained.sum()),
        "proportion_variation_explained": float(
            explained.sum() / max(trace, _EPS)
        ),
        "minimum_cluster_proportion_explained": float(
            cluster_table["variance_proportion"].min()
            if len(cluster_table)
            else 0.0
        ),
        "maximum_second_eigenvalue": float(
            cluster_table["eigenvalue_2"].max()
            if len(cluster_table)
            else 0.0
        ),
        "minimum_rs_own": float(
            feature_table["rs_own"].min()
            if len(feature_table)
            else 0.0
        ),
        "maximum_one_minus_r2_ratio": float(
            feature_table["rs_ratio"].max()
            if len(feature_table)
            else 0.0
        ),
        "mean_abs_within_cluster_correlation": float(
            np.mean(within_values) if within_values else 0.0
        ),
        "mean_abs_between_cluster_correlation": float(
            np.mean(between_values) if between_values else 0.0
        ),
        "mean_abs_intercluster_component_correlation": float(
            np.mean(offdiag) if offdiag.size else 0.0
        ),
    }
    return intercluster, summary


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
    partition_backend: str,
    max_second_eigenvalue: float | None,
    proportion: float | None,
    factor_cache: dict[tuple[int, ...], _ClusterFactors],
) -> ClusterModel:
    n_features = corr.shape[0]
    coefficients = np.zeros((n_features, len(clusters)), dtype=np.float64)
    if legacy_tables:
        rows, cluster_rows = _legacy_principal_correlation_tables(
            clusters, corr, names, coefficients, factor_cache
        )
    else:
        rows, cluster_rows = _component_tables(
            clusters, corr, names, component, coefficients, factor_cache
        )
    feature_table = (
        pd.DataFrame(rows).sort_values("feature_index").reset_index(drop=True)
        if rows
        else pd.DataFrame()
    )
    cluster_table = pd.DataFrame(cluster_rows)
    intercluster_correlation, structure_summary = _cluster_separation_diagnostics(
        clusters,
        corr,
        coefficients,
        feature_table,
        cluster_table,
    )
    return ClusterModel(
        clusters=clusters,
        correlation=corr,
        feature_table=feature_table,
        cluster_table=cluster_table,
        backend=decision_actual,
        device=decision_device,
        backend_reason=decision_reason,
        partition_backend=partition_backend,
        component=component,
        matrix=matrix,
        means=means,
        scales=scales,
        score_coefficients=coefficients,
        max_second_eigenvalue=max_second_eigenvalue,
        proportion=proportion,
        intercluster_correlation=intercluster_correlation,
        structure_summary=structure_summary,
    )


def _legacy_principal_correlation_tables(
    clusters: list[list[int]],
    corr: np.ndarray,
    names: list[str],
    coefficients: np.ndarray,
    cache: dict[tuple[int, ...], _ClusterFactors],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    factors = [
        _ensure_eigen(_cluster_factors(corr, cluster, cache)) for cluster in clusters
    ]
    sigmas = [np.sqrt(max(float(item.dominant_quad), _EPS)) for item in factors]
    rows: list[dict[str, Any]] = []
    for cluster_id, cluster in enumerate(clusters):
        vector = factors[cluster_id].dominant_vector
        variance = float(factors[cluster_id].dominant_value)
        sigma = sigmas[cluster_id]
        for local_idx, feature in enumerate(cluster):
            coefficients[feature, cluster_id] = float(vector[local_idx])
            own_cov = float(corr[feature, cluster] @ vector)
            rs_own = (own_cov / sigma) ** 2
            competitors = []
            for other_id, other in enumerate(clusters):
                if other_id == cluster_id:
                    continue
                other_vector = factors[other_id].dominant_vector
                covariance = float(corr[feature, other] @ other_vector)
                competitors.append((covariance / sigmas[other_id]) ** 2)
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
        vals = factors[cluster_id].top_values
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
    cache: dict[tuple[int, ...], _ClusterFactors],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    factors = [_cluster_factors(matrix, cluster, cache) for cluster in clusters]
    rows: list[dict[str, Any]] = []
    for cluster_id, cluster in enumerate(clusters):
        item = factors[cluster_id]
        if component == "centroid":
            vector, variance, quad = (
                item.centroid_vector,
                item.centroid_quad,
                item.centroid_quad,
            )
        else:
            _ensure_eigen(item)
            vector, variance, quad = (
                item.dominant_vector,
                float(item.dominant_value),
                float(item.dominant_quad),
            )
        for local_idx, feature in enumerate(cluster):
            coefficients[feature, cluster_id] = float(vector[local_idx])
            rs_own = _squared_correlation(matrix, feature, cluster, vector, quad)
            competitors = []
            for other_id in range(len(clusters)):
                if other_id == cluster_id:
                    continue
                other_factors = factors[other_id]
                if component == "centroid":
                    other_vector = other_factors.centroid_vector
                    other_quad = other_factors.centroid_quad
                else:
                    _ensure_eigen(other_factors)
                    other_vector = other_factors.dominant_vector
                    other_quad = float(other_factors.dominant_quad)
                competitors.append(
                    _squared_correlation(
                        matrix,
                        feature,
                        clusters[other_id],
                        other_vector,
                        other_quad,
                    )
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
        item = _ensure_eigen(factors[cluster_id])
        vals = item.top_values
        cluster_rows.append(
            {
                "cluster": cluster_id,
                "n_features": len(cluster),
                "eigenvalue_1": float(vals[0]),
                "eigenvalue_2": float(vals[1]),
                "variance_proportion": _explained_proportion(item, component),
            }
        )
    return rows, cluster_rows
