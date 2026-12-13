"""Scikit-learn compatible mixed-type variable selector."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from ._backend import native_available
from .clustering import ClusterModel, cluster_variables
from .preprocessing import MixedDataEncoder

try:
    from . import _native
except ImportError:
    _native = None

_EPS = np.finfo(np.float64).eps


@dataclass
class _CollapseColumn:
    indices: np.ndarray
    mode: str
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    direction: np.ndarray | None = None


class _CollapseProjector:
    """Reuse the training collapse that feeds ``cluster_variables``.

    Single-column groups are copied. Wider groups keep the training mean,
    scale, and leading eigenvector of the standardized Gram matrix so new
    rows use the same axis as ``_collapse_groups``.
    """

    def __init__(self, columns: list[_CollapseColumn]) -> None:
        self.columns = columns

    @classmethod
    def fit_transform(
        cls,
        encoded: np.ndarray,
        groups: np.ndarray,
        n_groups: int,
    ) -> tuple[_CollapseProjector, np.ndarray]:
        """Fit collapse state and return the training projection in one pass."""
        columns: list[_CollapseColumn] = []
        projected: list[np.ndarray] = []
        raw_values = np.asarray(encoded)

        # Binary WOE and regression target-mean encoding normally produce one
        # encoded column per original feature. In that common case collapse is
        # exactly the identity: reuse the existing encoded matrix instead of
        # allocating and populating a second full float64 matrix.
        identity_groups = (
            raw_values.ndim == 2
            and raw_values.shape[1] == n_groups
            and groups.shape == (n_groups,)
            and np.array_equal(groups, np.arange(n_groups, dtype=groups.dtype))
        )
        if identity_groups:
            columns = [
                _CollapseColumn(
                    indices=np.asarray([group_id], dtype=np.int64),
                    mode="single",
                )
                for group_id in range(n_groups)
            ]
            return cls(columns), raw_values

        if (
            _native is not None
            and hasattr(_native, "fit_collapse_projector")
        ):
            try:
                native_projector, projected = _native.fit_collapse_projector(
                    np.ascontiguousarray(raw_values, dtype=np.float64),
                    np.ascontiguousarray(groups, dtype=np.int64),
                    int(n_groups),
                )
                return native_projector, np.asarray(
                    projected,
                    dtype=np.float64,
                )
            except Exception:
                pass

        values = np.asarray(raw_values, dtype=np.float64)
        for group_id in range(n_groups):
            indices = np.flatnonzero(groups == group_id)
            block = np.asarray(values[:, indices], dtype=np.float64)
            if block.shape[1] == 1:
                columns.append(_CollapseColumn(indices=indices, mode="single"))
                projected.append(block[:, 0])
                continue
            mean = block.mean(axis=0)
            scale = block.std(axis=0)
            scale = np.where(scale > _EPS, scale, 1.0)
            standardized = (block - mean) / scale
            try:
                covariance = standardized.T @ standardized
                eigenvalues, vectors = np.linalg.eigh(covariance)
                direction = vectors[:, int(np.argmax(eigenvalues))]
                columns.append(
                    _CollapseColumn(
                        indices=indices.copy(),
                        mode="svd",
                        mean=np.asarray(mean, dtype=np.float64).copy(),
                        scale=np.asarray(scale, dtype=np.float64).copy(),
                        direction=np.asarray(direction, dtype=np.float64).copy(),
                    )
                )
                projected.append(standardized @ direction)
            except np.linalg.LinAlgError:
                columns.append(
                    _CollapseColumn(
                        indices=indices.copy(),
                        mode="mean",
                        mean=np.asarray(mean, dtype=np.float64).copy(),
                        scale=np.asarray(scale, dtype=np.float64).copy(),
                    )
                )
                projected.append(standardized.mean(axis=1))

        matrix = (
            np.column_stack(projected)
            if projected
            else np.empty((values.shape[0], 0), dtype=np.float64)
        )
        return cls(columns), matrix

    @classmethod
    def fit(
        cls,
        encoded: np.ndarray,
        groups: np.ndarray,
        n_groups: int,
    ) -> _CollapseProjector:
        projector, _ = cls.fit_transform(encoded, groups, n_groups)
        return projector

    def transform(self, encoded: np.ndarray) -> np.ndarray:
        values = np.asarray(encoded, dtype=np.float64)
        projected: list[np.ndarray] = []
        for state in self.columns:
            block = np.asarray(values[:, state.indices], dtype=np.float64)
            if state.mode == "single":
                projected.append(block[:, 0])
                continue
            standardized = (block - state.mean) / state.scale
            if state.mode == "svd":
                projected.append(standardized @ state.direction)
            else:
                projected.append(standardized.mean(axis=1))
        if not projected:
            return np.empty((values.shape[0], 0), dtype=np.float64)
        return np.column_stack(projected)


class VarClusACE(TransformerMixin, BaseEstimator):
    """Automatically preprocess, cluster, and preselect mixed tabular features.

    The default ``output='encoded'`` produces a fully numerical matrix suitable
    for ordinary scikit-learn estimators. ``output='original'`` uses the encoded
    representation only for selection and returns the selected raw columns,
    which is useful for estimators with native categorical handling.

    Default execution is intentionally adaptive: mixed-data encoding, safe
    feature screening, clustering effort, predictive weighting, and the number
    of representatives retained per cluster are resolved from the training data.
    """

    def __init__(
        self,
        *,
        encoding: str = "auto",
        max_bins: int | str = "auto",
        numeric_binning: str = "optimal",
        prebin_count: int = 64,
        bin_complexity_penalty: float = 0.0002,
        optimal_screening_threshold: float = 0.01,
        optimal_min_bin_fraction: float = 0.01,
        optimal_min_events: int = 5,
        optimal_min_nonevents: int = 5,
        smoothing: float | str = "auto",
        cv: int = 5,
        optimization: str = "auto",
        max_second_eigenvalue: float | str = "auto",
        max_clusters: int | None = None,
        representatives_per_cluster: int | str = "auto",
        supervised_weight: float | str = "auto",
        complementarity_weight: float | str = "auto",
        predictive_guardrail: bool = False,
        quality: str = "auto",
        backend: str = "auto",
        component: str = "principal",
        matrix: str = "correlation",
        proportion: float | None = None,
        screening: str = "auto",
        output: str = "encoded",
        categorical_features: list[str | int] | None = None,
        numerical_features: list[str | int] | None = None,
        integer_as_categorical: bool | str = "auto",
        add_missing_indicators: bool | str = "auto",
        max_categories: int = 256,
        min_category_count: int = 2,
        rare_category_fraction: float = 0.005,
        tuning_sample_size: int = 50_000,
        preprocessing_sample_size: int | str | None = "auto",
        clustering_sample_size: int | str | None = "auto",
        positive_label: Any | None = None,
        woe_clip: float = 8.0,
        n_jobs: int | None = None,
        random_state: int | None = 42,
    ) -> None:
        self.encoding = encoding
        self.max_bins = max_bins
        self.numeric_binning = numeric_binning
        self.prebin_count = prebin_count
        self.bin_complexity_penalty = bin_complexity_penalty
        self.optimal_screening_threshold = optimal_screening_threshold
        self.optimal_min_bin_fraction = optimal_min_bin_fraction
        self.optimal_min_events = optimal_min_events
        self.optimal_min_nonevents = optimal_min_nonevents
        self.smoothing = smoothing
        self.cv = cv
        self.optimization = optimization
        self.max_second_eigenvalue = max_second_eigenvalue
        self.max_clusters = max_clusters
        self.representatives_per_cluster = representatives_per_cluster
        self.supervised_weight = supervised_weight
        self.complementarity_weight = complementarity_weight
        self.predictive_guardrail = predictive_guardrail
        self.quality = quality
        self.backend = backend
        self.component = component
        self.matrix = matrix
        self.proportion = proportion
        self.screening = screening
        self.output = output
        self.categorical_features = categorical_features
        self.numerical_features = numerical_features
        self.integer_as_categorical = integer_as_categorical
        self.add_missing_indicators = add_missing_indicators
        self.max_categories = max_categories
        self.min_category_count = min_category_count
        self.rare_category_fraction = rare_category_fraction
        self.tuning_sample_size = tuning_sample_size
        self.preprocessing_sample_size = preprocessing_sample_size
        self.clustering_sample_size = clustering_sample_size
        self.positive_label = positive_label
        self.woe_clip = woe_clip
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any | None = None) -> VarClusACE:
        self._fit_internal(X, y, return_training_output=False)
        return self

    def fit_transform(self, X: Any, y: Any | None = None, **fit_params: Any) -> Any:
        del fit_params
        return self._fit_internal(X, y, return_training_output=True)

    def transform(self, X: Any) -> Any:
        check_is_fitted(self, "selected_feature_indices_")
        validate_data(self, X, reset=False, skip_check_array=True)
        if self.output == "original":
            return self._select_original(X)
        return self.preprocessor_.transform_feature_indices(
            X,
            self.selected_feature_indices_,
        )

    def get_support(self, indices: bool = False) -> np.ndarray:
        check_is_fitted(self, "support_mask_")
        return np.flatnonzero(self.support_mask_) if indices else self.support_mask_.copy()

    def get_feature_names_out(self, input_features: Any | None = None) -> np.ndarray:
        del input_features
        check_is_fitted(self, "selected_feature_names_out_")
        return self.selected_feature_names_out_.copy()

    def cluster_summary(self) -> pd.DataFrame:
        check_is_fitted(self, "cluster_model_")
        return self.cluster_model_.cluster_table.copy()

    def structure_summary(self) -> dict[str, float]:
        check_is_fitted(self, "cluster_model_")
        return dict(self.cluster_model_.structure_summary or {})

    def intercluster_correlations(self) -> pd.DataFrame:
        check_is_fitted(self, "cluster_model_")
        values = self.cluster_model_.intercluster_correlation
        if values is None:
            return pd.DataFrame()
        labels = [f"Cluster {i + 1}" for i in range(values.shape[0])]
        return pd.DataFrame(values, index=labels, columns=labels)

    def score_observations(self, X: Any) -> np.ndarray:
        """Score rows with the fitted cluster components.

        This does not replace :meth:`transform`, which still returns the
        selected columns. Rows are encoded, collapsed with the training axis,
        and then standardized for correlation or only centered for covariance.
        """
        check_is_fitted(self, ["cluster_model_", "collapse_projector_"])
        validate_data(self, X, reset=False, skip_check_array=True)
        encoded = self.preprocessor_.transform(X)
        collapsed = self.collapse_projector_.transform(encoded)
        active = collapsed[:, self.active_feature_indices_]
        return self.cluster_model_.score_observations(active)

    def feature_diagnostics(self) -> pd.DataFrame:
        check_is_fitted(self, "feature_diagnostics_")
        return self.feature_diagnostics_.copy()


    def binning_table(
        self,
        X: Any,
        y: Any,
        feature: str | int,
    ) -> pd.DataFrame:
        """Return the fitted numeric binning table used by preprocessing."""
        check_is_fitted(self, "preprocessor_")
        return self.preprocessor_.binning_table(X, y, feature)

    def _fit_internal(self, X: Any, y: Any | None, *, return_training_output: bool) -> Any:
        total_started = time.perf_counter()
        self._validate_params()
        validate_data(self, X, reset=True, skip_check_array=True)
        preprocessing_started = time.perf_counter()
        self.preprocessor_ = MixedDataEncoder(
            encoding=self.encoding,
            max_bins=self.max_bins,
            numeric_binning=self.numeric_binning,
            prebin_count=self.prebin_count,
            bin_complexity_penalty=self.bin_complexity_penalty,
            optimal_screening_threshold=self.optimal_screening_threshold,
            optimal_min_bin_fraction=self.optimal_min_bin_fraction,
            optimal_min_events=self.optimal_min_events,
            optimal_min_nonevents=self.optimal_min_nonevents,
            smoothing=self.smoothing,
            cv=self.cv,
            optimization=self.optimization,
            categorical_features=self.categorical_features,
            numerical_features=self.numerical_features,
            integer_as_categorical=self.integer_as_categorical,
            add_missing_indicators=self.add_missing_indicators,
            max_categories=self.max_categories,
            min_category_count=self.min_category_count,
            rare_category_fraction=self.rare_category_fraction,
            tuning_sample_size=self.tuning_sample_size,
            positive_label=self.positive_label,
            woe_clip=self.woe_clip,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        n_rows = int(len(X))
        n_input_features = int(X.shape[1])
        if return_training_output:
            preprocessing_indices = np.arange(n_rows, dtype=np.int64)
            encoded = self.preprocessor_.fit_transform(X, y)
            clustering_indices = preprocessing_indices
        else:
            clustering_size = self._resolve_clustering_sample_size(
                n_rows,
                n_input_features,
            )
            preprocessing_size = self._resolve_preprocessing_sample_size(
                n_rows,
                clustering_size,
            )
            preprocessing_indices = self._clustering_sample_indices(
                y,
                n_rows,
                preprocessing_size,
            )
            X_pre = self._take_rows(X, preprocessing_indices)
            y_pre = None if y is None else np.asarray(y)[preprocessing_indices]
            encoded_pre = self.preprocessor_.fit_transform(X_pre, y_pre)
            if clustering_size >= preprocessing_size:
                clustering_indices = preprocessing_indices
                encoded = encoded_pre
            else:
                local_indices = self._clustering_sample_indices(
                    y_pre,
                    preprocessing_size,
                    clustering_size,
                )
                clustering_indices = preprocessing_indices[local_indices]
                encoded = encoded_pre[local_indices]
        preprocessing_seconds = time.perf_counter() - preprocessing_started
        self.preprocessing_sample_rows_ = int(len(preprocessing_indices))
        self.n_samples_fit_ = n_rows
        self.n_features_in_ = self.preprocessor_.n_features_in_
        self.feature_names_in_ = self.preprocessor_.feature_names_in_.copy()

        profiling_started = time.perf_counter()
        self.input_profile_ = self._profile_input(X)
        profiling_seconds = time.perf_counter() - profiling_started

        collapse_started = time.perf_counter()
        self.collapse_projector_, representative_matrix = (
            _CollapseProjector.fit_transform(
                encoded,
                self.preprocessor_.feature_groups_,
                self.n_features_in_,
            )
        )
        collapse_seconds = time.perf_counter() - collapse_started

        screening_started = time.perf_counter()
        self.feature_status_ = self._screen_features(representative_matrix)
        self.active_feature_indices_ = np.flatnonzero(
            np.isin(self.feature_status_, ["active", "fallback"])
        ).astype(np.int64)
        self.active_features_ = self.feature_names_in_[self.active_feature_indices_]
        self.dropped_feature_indices_ = np.flatnonzero(
            ~np.isin(self.feature_status_, ["active", "fallback"])
        ).astype(np.int64)
        self.dropped_features_ = self.feature_names_in_[self.dropped_feature_indices_]
        screening_seconds = time.perf_counter() - screening_started

        self.quality_ = self._resolve_quality(
            len(self.active_feature_indices_),
            self.n_samples_fit_,
        )
        threshold, proportion = self._clustering_controls()
        active_matrix = representative_matrix[:, self.active_feature_indices_]
        if return_training_output:
            clustering_matrix = self._clustering_view(active_matrix)
            selection_y = y
        else:
            clustering_matrix = active_matrix
            self.clustering_sample_rows_ = int(len(clustering_indices))
            selection_y = None if y is None else np.asarray(y)[clustering_indices]
        clustering_started = time.perf_counter()
        local_model = cluster_variables(
            clustering_matrix,
            max_second_eigenvalue=threshold,
            max_clusters=self.max_clusters,
            quality=self.quality_,
            feature_names=list(self.active_features_),
            backend=self.backend,
            component=self.component,
            matrix=self.matrix,
            proportion=proportion,
        )
        self.cluster_model_ = self._remap_cluster_model(
            local_model,
            self.active_feature_indices_,
        )
        self.backend_ = self.cluster_model_.backend
        self.device_ = self.cluster_model_.device
        self.backend_reason_ = self.cluster_model_.backend_reason
        self.native_available_ = native_available()
        self.gpu_used_ = self.backend_ == "gpu"
        clustering_seconds = time.perf_counter() - clustering_started

        selection_started = time.perf_counter()
        self._select_representatives(selection_y, representative_matrix)
        selection_seconds = time.perf_counter() - selection_started

        output_started = time.perf_counter()
        output = None
        if return_training_output:
            if self.output == "original":
                output = self._select_original(X)
            else:
                output = encoded[:, self.selected_encoded_indices_]
        output_seconds = time.perf_counter() - output_started
        total_seconds = time.perf_counter() - total_started
        self.timings_ = {
            "preprocessing": float(preprocessing_seconds),
            "input_profiling": float(profiling_seconds),
            "group_collapse": float(collapse_seconds),
            "screening": float(screening_seconds),
            "clustering": float(clustering_seconds),
            "selection_and_diagnostics": float(selection_seconds),
            "output_slice": float(output_seconds),
            "total_fit": float(total_seconds),
        }
        self.diagnostics_["timings_seconds"] = self.timings_.copy()
        if return_training_output:
            return output
        return self

    def _profile_input(self, X: Any) -> pd.DataFrame:
        cached = getattr(self.preprocessor_, "input_profile_", None)
        if cached is not None and len(cached) == self.n_features_in_:
            return cached.copy(deep=False)

        if isinstance(X, pd.DataFrame):
            frame = X.loc[:, list(self.feature_names_in_)]
        else:
            array = np.asarray(X)
            frame = pd.DataFrame(array, columns=list(self.feature_names_in_))

        rows: list[dict[str, Any]] = []
        for feature_index, name in enumerate(self.feature_names_in_):
            series = frame[name]
            kind = self.preprocessor_.feature_kinds_[name]
            if kind == "datetime":
                converted = pd.to_datetime(series, errors="coerce")
                missing = converted.isna().to_numpy()
                n_unique = int(converted[~missing].nunique(dropna=True))
            elif kind == "numerical":
                values = pd.to_numeric(series, errors="coerce").to_numpy(
                    dtype=np.float64
                )
                missing = ~np.isfinite(values)
                observed = values[~missing]
                n_unique = int(pd.unique(observed).size) if observed.size else 0
            else:
                missing = series.isna().to_numpy()
                observed = series.loc[~missing].astype("string")
                n_unique = int(observed.nunique(dropna=True))

            n_missing = int(missing.sum())
            n_observed = int(len(series) - n_missing)
            rows.append(
                {
                    "feature_index": feature_index,
                    "feature": name,
                    "input_kind": kind,
                    "input_dtype": str(series.dtype),
                    "n_unique": n_unique,
                    "unique_ratio": float(n_unique / max(n_observed, 1)),
                    "missing_rate": float(n_missing / max(len(series), 1)),
                    "constant": bool(n_unique <= 1),
                    "all_missing": bool(n_observed == 0),
                }
            )
        return pd.DataFrame(rows)

    def _screen_features(self, representative_matrix: np.ndarray) -> np.ndarray:
        n_features = self.n_features_in_
        status = np.full(n_features, "active", dtype=object)
        if self.screening == "none" or n_features == 0:
            self.screening_summary_ = {"active": int(n_features)}
            return status

        quality = np.nan_to_num(
            self.preprocessor_.original_feature_quality_,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        variances = np.var(representative_matrix, axis=0, dtype=np.float64)
        supervised = self.preprocessor_.mode_ != "unsupervised"

        for row in self.input_profile_.itertuples(index=False):
            idx = int(row.feature_index)
            if bool(row.all_missing):
                status[idx] = "all_missing"
                continue
            if (
                supervised
                and row.input_kind == "categorical"
                and int(row.n_unique) >= 50
                and float(row.unique_ratio) >= 0.95
                and float(quality[idx]) <= 0.001
            ):
                status[idx] = "identifier_like"
                continue
            if bool(row.constant) or float(variances[idx]) <= 1e-12:
                status[idx] = "constant"

        if not np.isin(status, ["active", "fallback"]).any() and n_features:
            candidates = np.flatnonzero(status != "all_missing")
            if candidates.size == 0:
                fallback = 0
            else:
                fallback = int(candidates[np.argmax(quality[candidates])])
            status[fallback] = "fallback"

        counts = pd.Series(status, dtype="object").value_counts().to_dict()
        self.screening_summary_ = {str(key): int(value) for key, value in counts.items()}
        return status

    def _remap_cluster_model(
        self,
        model: ClusterModel,
        active_indices: np.ndarray,
    ) -> ClusterModel:
        table = model.feature_table.copy()
        if not table.empty:
            local_indices = table["feature_index"].to_numpy(dtype=np.int64)
            original_indices = active_indices[local_indices]
            table["feature_index"] = original_indices
            table["feature"] = self.feature_names_in_[original_indices]
            table = table.sort_values("feature_index").reset_index(drop=True)
        clusters = [
            [int(active_indices[local_index]) for local_index in cluster]
            for cluster in model.clusters
        ]
        return ClusterModel(
            clusters=clusters,
            correlation=model.correlation,
            feature_table=table,
            cluster_table=model.cluster_table.copy(),
            backend=model.backend,
            device=model.device,
            backend_reason=model.backend_reason,
            component=model.component,
            matrix=model.matrix,
            means=None if model.means is None else model.means.copy(),
            scales=None if model.scales is None else model.scales.copy(),
            score_coefficients=(
                None
                if model.score_coefficients is None
                else model.score_coefficients.copy()
            ),
            max_second_eigenvalue=model.max_second_eigenvalue,
            proportion=model.proportion,
            intercluster_correlation=(
                None
                if model.intercluster_correlation is None
                else model.intercluster_correlation.copy()
            ),
            structure_summary=(
                None if model.structure_summary is None else dict(model.structure_summary)
            ),
        )

    def _select_representatives(
        self,
        y: Any | None,
        representative_matrix: np.ndarray,
    ) -> None:
        table = self.cluster_model_.feature_table.copy()
        quality = np.nan_to_num(
            self.preprocessor_.original_feature_quality_,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        predictive_rank, predictive_score, signal_strength = self._predictive_scores(
            quality
        )
        weight = self._resolve_supervised_weight(y, signal_strength)

        if not table.empty:
            indices = table["feature_index"].to_numpy(dtype=int)
            table["predictive_quality"] = quality[indices]
            table["predictive_rank"] = predictive_rank[indices]
            table["predictive_score"] = predictive_score[indices]
            structural = 1.0 / (1.0 + table["rs_ratio"].to_numpy(dtype=float))
            table["structural_score"] = structural
            table["selection_score"] = (
                (1.0 - weight) * structural
                + weight * table["predictive_score"].to_numpy(dtype=float)
            )
        else:
            table["predictive_quality"] = pd.Series(dtype=float)
            table["predictive_rank"] = pd.Series(dtype=float)
            table["predictive_score"] = pd.Series(dtype=float)
            table["structural_score"] = pd.Series(dtype=float)
            table["selection_score"] = pd.Series(dtype=float)

        selected: list[int] = []
        representatives: dict[int, int] = {}
        incremental_scores: dict[int, float] = {}
        complementarity_weight = self._resolve_complementarity_weight(
            y,
            signal_strength,
        )
        residual_state = self._prepare_incremental_residual(
            representative_matrix,
            y,
            table,
        )

        grouped = {
            int(cluster_id): group.copy()
            for cluster_id, group in table.groupby("cluster", sort=True)
        }
        cluster_order = sorted(
            grouped,
            key=lambda cluster_id: (
                float(grouped[cluster_id]["predictive_score"].max()),
                float(grouped[cluster_id]["selection_score"].max()),
            ),
            reverse=True,
        )
        for cluster_id in cluster_order:
            group = grouped[cluster_id]
            n_keep = self._resolve_representatives_for_cluster(cluster_id, group)
            representatives[cluster_id] = n_keep
            remaining = group.copy()
            for _ in range(n_keep):
                if remaining.empty:
                    break
                candidate_indices = remaining["feature_index"].to_numpy(dtype=int)
                incremental = self._incremental_scores(
                    residual_state,
                    candidate_indices,
                )
                base = remaining["selection_score"].to_numpy(dtype=float)
                combined = (
                    (1.0 - complementarity_weight) * base
                    + complementarity_weight * incremental
                )
                order = np.lexsort(
                    (
                        remaining["feature_index"].to_numpy(dtype=int),
                        remaining["rs_ratio"].to_numpy(dtype=float),
                        -combined,
                    )
                )
                chosen_position = int(order[0])
                chosen_index = int(candidate_indices[chosen_position])
                selected.append(chosen_index)
                incremental_scores[chosen_index] = float(
                    incremental[chosen_position]
                )
                self._update_incremental_residual(
                    residual_state,
                    chosen_index,
                )
                remaining = remaining.loc[
                    remaining["feature_index"] != chosen_index
                ]

        selected = sorted(set(selected))

        # Supervised guardrail: clustering is a compression device, not a reason
        # to discard the strongest standalone predictors.  Preserve a compact
        # set of the best OOF predictors even when several fall in one cluster.
        # This makes the default selector predictive-first while the residual
        # score above still rewards complementary information.
        predictive_guardrail: list[int] = []
        if (
            self.predictive_guardrail
            and y is not None
            and self.preprocessor_.target_type_ == "binary"
            and signal_strength > 0.0
            and self.active_feature_indices_.size
        ):
            active = np.asarray(self.active_feature_indices_, dtype=np.int64)
            guard_count = min(10, max(1, int(np.ceil(np.sqrt(len(active))))))
            order = np.lexsort((active, -predictive_score[active], -quality[active]))
            predictive_guardrail = [
                int(index) for index in active[order[:guard_count]]
                if quality[int(index)] > 0.0
            ]
            selected = sorted(set(selected).union(predictive_guardrail))

        if not selected and self.active_feature_indices_.size:
            if table.empty:
                selected = [int(self.active_feature_indices_[0])]
            else:
                selected = [
                    int(
                        table.sort_values(
                            ["selection_score", "rs_ratio"],
                            ascending=[False, True],
                        ).iloc[0]["feature_index"]
                    )
                ]

        self.representatives_per_cluster_ = representatives
        self.predictive_guardrail_features_ = self.feature_names_in_[
            np.asarray(predictive_guardrail, dtype=np.int64)
        ]
        self.signal_strength_ = float(signal_strength)
        self.supervised_weight_ = float(weight)
        self.selected_feature_indices_ = np.asarray(selected, dtype=np.int64)
        self.selected_features_ = self.feature_names_in_[self.selected_feature_indices_]
        self.support_mask_ = np.zeros(self.n_features_in_, dtype=bool)
        self.support_mask_[self.selected_feature_indices_] = True

        groups = self.preprocessor_.feature_groups_
        self.selected_encoded_indices_ = np.flatnonzero(
            np.isin(groups, self.selected_feature_indices_)
        )
        encoded_names = self.preprocessor_.get_feature_names_out()
        self.selected_encoded_features_ = encoded_names[self.selected_encoded_indices_]
        self.selected_feature_names_out_ = (
            self.selected_features_.copy()
            if self.output == "original"
            else self.selected_encoded_features_.copy()
        )

        table["incremental_score"] = (
            table["feature_index"].map(incremental_scores).fillna(0.0)
        )
        table["complementarity_weight"] = float(complementarity_weight)
        table["status"] = [
            self.feature_status_[int(index)]
            for index in table["feature_index"].to_numpy(dtype=int)
        ]
        table["eligible"] = True
        table["selected"] = table["feature_index"].isin(selected)

        rejected_indices = self.dropped_feature_indices_
        rejected = pd.DataFrame(
            {
                "feature_index": rejected_indices,
                "feature": self.feature_names_in_[rejected_indices],
                "cluster": -1,
                "rs_own": np.nan,
                "rs_nearest": np.nan,
                "rs_ratio": np.nan,
                "component_loading": 0.0,
                "predictive_quality": quality[rejected_indices],
                "predictive_rank": predictive_rank[rejected_indices],
                "predictive_score": predictive_score[rejected_indices],
                "structural_score": 0.0,
                "selection_score": 0.0,
                "incremental_score": 0.0,
                "complementarity_weight": float(complementarity_weight),
                "status": self.feature_status_[rejected_indices],
                "eligible": False,
                "selected": False,
            }
        )
        diagnostics = pd.concat([table, rejected], ignore_index=True, sort=False)

        profile = self.input_profile_.copy()
        preprocessor_diagnostics = self.preprocessor_.feature_diagnostics().rename(
            columns={"quality": "preprocessing_quality"}
        )
        diagnostics = diagnostics.merge(
            profile,
            on=["feature_index", "feature"],
            how="left",
        )
        diagnostics = diagnostics.merge(
            preprocessor_diagnostics,
            on="feature",
            how="left",
            suffixes=("", "_encoding"),
        )
        self.feature_diagnostics_ = diagnostics.sort_values(
            ["eligible", "cluster", "selected", "selection_score", "feature_index"],
            ascending=[False, True, False, False, True],
        ).reset_index(drop=True)

        cluster_summary = self.cluster_model_.cluster_table.copy()
        if not cluster_summary.empty:
            cluster_summary["n_selected"] = (
                cluster_summary["cluster"]
                .map(representatives)
                .fillna(0)
                .astype(int)
            )
        self.cluster_model_.cluster_table = cluster_summary

        self.best_params_ = {
            "encoding": self.preprocessor_.mode_,
            "optimization": self.preprocessor_.optimization_,
            "quality": self.quality_,
            "preprocessing_n_jobs": int(self.preprocessor_.n_jobs_),
            "preprocessing_sample_rows": int(self.preprocessing_sample_rows_),
            "clustering_sample_rows": int(self.clustering_sample_rows_),
            "backend": self.backend_,
            "screening": self.screening,
            "component": self.component,
            "matrix": self.matrix,
            "max_second_eigenvalue": self.cluster_model_.max_second_eigenvalue,
            "proportion": self.cluster_model_.proportion,
            "representatives_per_cluster": representatives,
            "supervised_weight": weight,
            "complementarity_weight": complementarity_weight,
            "signal_strength": signal_strength,
            "predictive_guardrail": bool(self.predictive_guardrail),
            "predictive_guardrail_count": len(predictive_guardrail),
        }
        self.diagnostics_ = {
            "n_input_features": int(self.n_features_in_),
            "n_active_features": int(len(self.active_feature_indices_)),
            "n_screened_features": int(len(self.dropped_feature_indices_)),
            "screening_summary": self.screening_summary_.copy(),
            "n_encoded_features": int(len(encoded_names)),
            "n_clusters": int(len(self.cluster_model_.clusters)),
            "sas_cluster_summary": dict(self.cluster_model_.structure_summary or {}),
            "n_selected_original_features": int(len(self.selected_feature_indices_)),
            "predictive_guardrail": bool(self.predictive_guardrail),
            "predictive_guardrail_count": int(len(predictive_guardrail)),
            "n_selected_encoded_features": int(len(self.selected_encoded_indices_)),
            "target_type": self.preprocessor_.target_type_,
            "encoding_mode": self.preprocessor_.mode_,
            "quality": self.quality_,
            "preprocessing_n_jobs": int(self.preprocessor_.n_jobs_),
            "preprocessing_sample_rows": int(self.preprocessing_sample_rows_),
            "preprocessing_sample_fraction": float(
                self.preprocessing_sample_rows_ / max(self.n_samples_fit_, 1)
            ),
            "clustering_sample_rows": int(self.clustering_sample_rows_),
            "clustering_sample_fraction": float(
                self.clustering_sample_rows_ / max(self.n_samples_fit_, 1)
            ),
            "backend": self.backend_,
            "component": self.component,
            "matrix": self.matrix,
            "proportion": self.cluster_model_.proportion,
            "device": self.device_,
            "backend_reason": self.backend_reason_,
            "native_available": bool(self.native_available_),
            "gpu_used": bool(self.gpu_used_),
            "output": self.output,
        }

    def _resolve_complementarity_weight(
        self,
        y: Any | None,
        signal_strength: float,
    ) -> float:
        if not isinstance(self.predictive_guardrail, (bool, np.bool_)):
            raise ValueError("predictive_guardrail must be a boolean.")
        if self.complementarity_weight != "auto":
            value = float(self.complementarity_weight)
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    "complementarity_weight must be in [0, 1] or 'auto'."
                )
            return value
        if (
            y is None
            or self.preprocessor_.target_type_ != "binary"
            or signal_strength <= 0.0
        ):
            return 0.0
        return float(0.25 + 0.30 * signal_strength)

    def _prepare_incremental_residual(
        self,
        representative_matrix: np.ndarray,
        y: Any | None,
        table: pd.DataFrame,
    ) -> dict[str, Any] | None:
        if (
            y is None
            or self.preprocessor_.target_type_ != "binary"
            or table.empty
        ):
            return None
        target = np.asarray(y)
        classes = np.unique(target)
        if classes.size != 2:
            return None
        target_binary = (target == classes[-1]).astype(np.float64)
        n_rows = len(target_binary)
        sample_size = min(n_rows, 20_000)
        if sample_size < n_rows:
            rng = np.random.default_rng(self.random_state)
            positives = np.flatnonzero(target_binary == 1.0)
            negatives = np.flatnonzero(target_binary == 0.0)
            n_pos = max(1, int(round(sample_size * len(positives) / n_rows)))
            n_pos = min(n_pos, len(positives))
            n_neg = min(sample_size - n_pos, len(negatives))
            indices = np.concatenate(
                [
                    rng.choice(positives, size=n_pos, replace=False),
                    rng.choice(negatives, size=n_neg, replace=False),
                ]
            )
            indices.sort()
        else:
            indices = np.arange(n_rows)

        feature_indices = table["feature_index"].to_numpy(dtype=int)
        if (
            _native is not None
            and hasattr(_native, "prepare_incremental_residual")
        ):
            try:
                return _native.prepare_incremental_residual(
                    np.ascontiguousarray(
                        representative_matrix,
                        dtype=np.float64,
                    ),
                    np.ascontiguousarray(
                        target_binary,
                        dtype=np.float64,
                    ),
                    [int(index) for index in indices],
                    [int(index) for index in feature_indices],
                )
            except Exception:
                pass

        values = np.asarray(
            representative_matrix[np.ix_(indices, feature_indices)],
            dtype=np.float64,
        )
        means = values.mean(axis=0)
        scales = values.std(axis=0)
        scales = np.where(scales > _EPS, scales, 1.0)
        values = (values - means) / scales
        target_sample = target_binary[indices]
        target_sample -= target_sample.mean()
        target_scale = target_sample.std()
        if target_scale <= _EPS:
            return None
        residual = target_sample / target_scale
        positions = {
            int(feature_index): position
            for position, feature_index in enumerate(feature_indices)
        }
        return {
            "values": values,
            "positions": positions,
            "residual": residual,
        }

    @staticmethod
    def _incremental_scores(
        state: dict[str, Any] | None,
        feature_indices: np.ndarray,
    ) -> np.ndarray:
        if state is None or feature_indices.size == 0:
            return np.zeros(len(feature_indices), dtype=np.float64)
        if hasattr(state, "scores"):
            try:
                return np.asarray(
                    state.scores([int(index) for index in feature_indices]),
                    dtype=np.float64,
                )
            except Exception:
                pass
        positions = np.asarray(
            [state["positions"][int(index)] for index in feature_indices],
            dtype=np.int64,
        )
        values = state["values"][:, positions]
        residual = state["residual"]
        scores = np.abs(values.T @ residual) / max(len(residual), 1)
        return np.clip(scores, 0.0, 1.0)

    @staticmethod
    def _update_incremental_residual(
        state: dict[str, Any] | None,
        feature_index: int,
    ) -> None:
        if state is None:
            return
        if hasattr(state, "update"):
            try:
                state.update(int(feature_index))
                return
            except Exception:
                pass
        position = state["positions"].get(int(feature_index))
        if position is None:
            return
        values = state["values"][:, int(position)]
        denominator = float(values @ values)
        if denominator <= _EPS:
            return
        residual = state["residual"]
        coefficient = float(values @ residual) / denominator
        state["residual"] = residual - coefficient * values

    def _predictive_scores(
        self,
        quality: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        quality = np.asarray(quality, dtype=np.float64)
        zeros = np.zeros_like(quality)
        if quality.size == 0 or self.preprocessor_.mode_ == "unsupervised":
            return zeros, zeros, 0.0

        positive = quality[quality > 1e-9]
        if positive.size == 0:
            return zeros, zeros, 0.0

        reference_gain = float(np.quantile(positive, 0.75))
        signal_strength = float(np.clip(reference_gain / 0.05, 0.0, 1.0))
        ranks = pd.Series(quality).rank(method="average", pct=True).to_numpy(dtype=float)
        ranks = np.where(quality > 0.0, ranks, 0.0)
        return ranks, ranks * signal_strength, signal_strength

    def _clustering_controls(self) -> tuple[float | None, float | None]:
        proportion = None if self.proportion is None else float(self.proportion)
        if self.component == "centroid":
            return None, proportion
        if self.max_second_eigenvalue == "auto":
            if proportion is not None or self.matrix == "covariance":
                return None, proportion
            return 1.0, None
        return float(self.max_second_eigenvalue), proportion

    def _resolve_quality(self, n_features: int, n_samples: int | None = None) -> str:
        if self.quality != "auto":
            return self.quality
        # Use the exact SAS-style refinement only when the matrix is narrow
        # enough that spectral work stays cheap even on very large samples.
        # Ordinary widths use balanced refinement; wide or merely large
        # interactive workloads use the fast path.
        if n_features > 1024:
            return "fast"
        if n_samples is not None and n_samples >= 250_000:
            if n_features <= 64:
                return "exact"
            if n_features <= 256:
                return "balanced"
            return "fast"
        if (n_samples is not None and n_samples >= 25_000) or n_features > 128:
            return "fast"
        return "balanced"

    def _resolve_preprocessing_sample_size(
        self,
        n_rows: int,
        clustering_rows: int,
    ) -> int:
        if self.preprocessing_sample_size is None:
            return n_rows
        if self.preprocessing_sample_size != "auto":
            return min(
                n_rows,
                max(2, int(self.preprocessing_sample_size)),
            )
        if n_rows <= 50_000:
            return n_rows
        target = max(20_000, min(50_000, int(clustering_rows) * 4))
        return min(n_rows, target)

    @staticmethod
    def _take_rows(X: Any, indices: np.ndarray) -> Any:
        if isinstance(X, pd.DataFrame):
            return X.iloc[indices].reset_index(drop=True)
        array = np.asarray(X)
        return array[indices]

    def _resolve_clustering_sample_size(self, n_rows: int, n_features: int) -> int:
        if self.clustering_sample_size is None:
            return n_rows
        if self.clustering_sample_size != "auto":
            return min(n_rows, max(2, int(self.clustering_sample_size)))
        if n_rows <= 20_000:
            return n_rows
        target = int(150_000_000 / max(n_features * n_features, 1))
        return min(n_rows, max(5_000, min(25_000, target)))

    def _clustering_sample_indices(
        self,
        y: Any | None,
        n_rows: int,
        sample_size: int,
    ) -> np.ndarray:
        if sample_size >= n_rows:
            return np.arange(n_rows, dtype=np.int64)
        rng = np.random.default_rng(self.random_state)
        target = None if y is None else np.asarray(y)
        if target is None or target.ndim != 1 or len(target) != n_rows:
            return np.sort(rng.choice(n_rows, size=sample_size, replace=False)).astype(np.int64)
        classes, inverse, counts = np.unique(target, return_inverse=True, return_counts=True)
        if len(classes) < 2:
            return np.sort(rng.choice(n_rows, size=sample_size, replace=False)).astype(np.int64)
        raw = sample_size * counts.astype(np.float64) / float(n_rows)
        per_class = np.minimum(np.floor(raw).astype(np.int64), counts)
        remainder = int(sample_size - per_class.sum())
        if remainder > 0:
            order = np.argsort(-(raw - per_class))
            for class_index in order:
                if remainder <= 0:
                    break
                available = int(counts[class_index] - per_class[class_index])
                if available <= 0:
                    continue
                take = min(available, remainder)
                per_class[class_index] += take
                remainder -= take
        pieces = []
        for class_index, take in enumerate(per_class):
            if take > 0:
                candidates = np.flatnonzero(inverse == class_index)
                pieces.append(rng.choice(candidates, size=int(take), replace=False))
        if not pieces:
            return np.sort(rng.choice(n_rows, size=sample_size, replace=False)).astype(np.int64)
        return np.sort(np.concatenate(pieces)).astype(np.int64)
    def _clustering_view(self, matrix: np.ndarray) -> np.ndarray:
        n_rows, n_features = matrix.shape
        sample_size = self._resolve_clustering_sample_size(n_rows, n_features)
        self.clustering_sample_rows_ = int(sample_size)
        if sample_size >= n_rows:
            return matrix
        rng = np.random.default_rng(self.random_state)
        indices = np.sort(rng.choice(n_rows, size=sample_size, replace=False))
        return matrix[indices]

    def _resolve_representatives_for_cluster(
        self,
        cluster_id: int,
        group: pd.DataFrame,
    ) -> int:
        if self.representatives_per_cluster != "auto":
            return min(int(self.representatives_per_cluster), len(group))
        if len(group) <= 1:
            return 1

        row = self.cluster_model_.cluster_table.loc[
            self.cluster_model_.cluster_table["cluster"] == cluster_id
        ]
        if row.empty:
            return 1
        eigenvalue_2 = float(row.iloc[0]["eigenvalue_2"])
        variance_proportion = float(row.iloc[0]["variance_proportion"])
        # Final classical variable clustering-style clusters are intended to be approximately
        # one-dimensional. Keep one representative by default. A second is
        # justified only when the final cluster is still structurally weak,
        # not merely because its second eigenvalue is moderately large.
        if eigenvalue_2 > 0.80 or (
            len(group) >= 8 and variance_proportion < 0.50
        ):
            return min(2, len(group))
        return 1

    @staticmethod
    def _collapse_groups(
        encoded: np.ndarray, groups: np.ndarray, n_groups: int
    ) -> np.ndarray:
        columns: list[np.ndarray] = []
        for group_id in range(n_groups):
            idx = np.flatnonzero(groups == group_id)
            block = np.asarray(encoded[:, idx])
            if block.shape[1] == 1:
                columns.append(block[:, 0])
                continue
            block64 = np.asarray(block, dtype=np.float64)
            centered = block64 - block64.mean(axis=0)
            scale = block64.std(axis=0)
            scale = np.where(scale > _EPS, scale, 1.0)
            standardized = centered / scale
            try:
                covariance = standardized.T @ standardized
                values, vectors = np.linalg.eigh(covariance)
                score = standardized @ vectors[:, int(np.argmax(values))]
            except np.linalg.LinAlgError:
                score = standardized.mean(axis=1)
            columns.append(score)
        return (
            np.column_stack(columns)
            if columns
            else np.empty((encoded.shape[0], 0), dtype=encoded.dtype)
        )

    def _select_original(self, X: Any) -> Any:
        if isinstance(X, pd.DataFrame):
            if X.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"X has {X.shape[1]} columns; expected {self.n_features_in_}."
                )
            missing = [name for name in self.feature_names_in_ if name not in X.columns]
            if missing:
                raise ValueError(f"X is missing fitted columns: {missing}")
            return X.loc[:, list(self.selected_features_)].copy()
        array = np.asarray(X)
        if array.ndim != 2:
            raise ValueError("X must be two-dimensional.")
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {array.shape[1]} columns; expected {self.n_features_in_}."
            )
        return array[:, self.selected_feature_indices_]

    def _resolve_supervised_weight(
        self,
        y: Any | None,
        signal_strength: float,
    ) -> float:
        if self.supervised_weight != "auto":
            value = float(self.supervised_weight)
            if not 0.0 <= value <= 1.0:
                raise ValueError("supervised_weight must be in [0, 1] or 'auto'.")
            return value
        if (
            y is None
            or self.preprocessor_.mode_ == "unsupervised"
            or signal_strength <= 0.0
        ):
            return 0.0
        return float(0.55 + 0.30 * signal_strength)

    def _validate_params(self) -> None:
        if self.output not in {"encoded", "original"}:
            raise ValueError("output must be 'encoded' or 'original'.")
        if self.quality not in {"auto", "fast", "balanced", "exact"}:
            raise ValueError(
                "quality must be 'auto', 'fast', 'balanced', or 'exact'."
            )
        if self.backend not in {"auto", "python", "rust", "gpu"}:
            raise ValueError("backend must be 'auto', 'python', 'rust', or 'gpu'.")
        if self.component not in {"principal", "centroid"}:
            raise ValueError("component must be 'principal' or 'centroid'.")
        if self.matrix not in {"correlation", "covariance"}:
            raise ValueError("matrix must be 'correlation' or 'covariance'.")
        if self.screening not in {"auto", "none"}:
            raise ValueError("screening must be 'auto' or 'none'.")
        if self.component == "centroid" and self.max_second_eigenvalue != "auto":
            raise ValueError(
                "component='centroid' cannot be combined with max_second_eigenvalue."
            )
        if self.proportion is not None:
            proportion = float(self.proportion)
            if not np.isfinite(proportion) or proportion <= 0.0:
                raise ValueError("proportion must be positive or None.")
        if (
            self.max_second_eigenvalue != "auto"
            and float(self.max_second_eigenvalue) < 0
        ):
            raise ValueError(
                "max_second_eigenvalue must be non-negative or 'auto'."
            )
        if self.max_clusters is not None and (
            not isinstance(self.max_clusters, (int, np.integer))
            or self.max_clusters < 1
        ):
            raise ValueError("max_clusters must be a positive integer or None.")
        if self.representatives_per_cluster != "auto" and (
            not isinstance(self.representatives_per_cluster, (int, np.integer))
            or self.representatives_per_cluster < 1
        ):
            raise ValueError(
                "representatives_per_cluster must be a positive integer or 'auto'."
            )
        if self.supervised_weight != "auto":
            value = float(self.supervised_weight)
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    "supervised_weight must be in [0, 1] or 'auto'."
                )
        if self.complementarity_weight != "auto":
            value = float(self.complementarity_weight)
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    "complementarity_weight must be in [0, 1] or 'auto'."
                )
        if (
            self.clustering_sample_size != "auto"
            and self.clustering_sample_size is not None
            and (
                not isinstance(self.clustering_sample_size, (int, np.integer))
                or self.clustering_sample_size < 2
            )
        ):
            raise ValueError(
                "clustering_sample_size must be an integer of at least 2, None, or 'auto'."
            )
