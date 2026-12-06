"""Scikit-learn compatible mixed-type variable selector."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from .clustering import ClusterModel, cluster_variables
from .preprocessing import MixedDataEncoder

_EPS = np.finfo(np.float64).eps


class VarClusACE(TransformerMixin, BaseEstimator):
    """Automatically preprocess, cluster, and preselect mixed tabular features.

    The default ``output='encoded'`` produces a fully numerical matrix suitable
    for ordinary scikit-learn estimators. ``output='original'`` uses the encoded
    representation only for selection and returns the selected raw columns,
    which is useful for estimators with native categorical handling.
    """

    def __init__(
        self,
        *,
        encoding: str = "auto",
        max_bins: int | str = "auto",
        smoothing: float | str = "auto",
        cv: int = 5,
        optimization: str = "auto",
        max_second_eigenvalue: float | str = "auto",
        max_clusters: int | None = None,
        representatives_per_cluster: int | str = "auto",
        supervised_weight: float | str = "auto",
        quality: str = "balanced",
        output: str = "encoded",
        categorical_features: list[str | int] | None = None,
        numerical_features: list[str | int] | None = None,
        integer_as_categorical: bool | str = "auto",
        add_missing_indicators: bool | str = "auto",
        max_categories: int = 256,
        min_category_count: int = 2,
        rare_category_fraction: float = 0.005,
        tuning_sample_size: int = 250_000,
        positive_label: Any | None = None,
        woe_clip: float = 8.0,
        n_jobs: int | None = None,
        random_state: int | None = 42,
    ) -> None:
        self.encoding = encoding
        self.max_bins = max_bins
        self.smoothing = smoothing
        self.cv = cv
        self.optimization = optimization
        self.max_second_eigenvalue = max_second_eigenvalue
        self.max_clusters = max_clusters
        self.representatives_per_cluster = representatives_per_cluster
        self.supervised_weight = supervised_weight
        self.quality = quality
        self.output = output
        self.categorical_features = categorical_features
        self.numerical_features = numerical_features
        self.integer_as_categorical = integer_as_categorical
        self.add_missing_indicators = add_missing_indicators
        self.max_categories = max_categories
        self.min_category_count = min_category_count
        self.rare_category_fraction = rare_category_fraction
        self.tuning_sample_size = tuning_sample_size
        self.positive_label = positive_label
        self.woe_clip = woe_clip
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any | None = None) -> "VarClusACE":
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
        encoded = self.preprocessor_.transform(X)
        return encoded[:, self.selected_encoded_indices_]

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

    def feature_diagnostics(self) -> pd.DataFrame:
        check_is_fitted(self, "feature_diagnostics_")
        return self.feature_diagnostics_.copy()

    def _fit_internal(self, X: Any, y: Any | None, *, return_training_output: bool) -> Any:
        self._validate_params()
        validate_data(self, X, reset=True, skip_check_array=True)
        self.preprocessor_ = MixedDataEncoder(
            encoding=self.encoding,
            max_bins=self.max_bins,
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
        encoded = self.preprocessor_.fit_transform(X, y)
        self.n_features_in_ = self.preprocessor_.n_features_in_
        self.feature_names_in_ = self.preprocessor_.feature_names_in_.copy()

        representative_matrix = self._collapse_groups(
            encoded,
            self.preprocessor_.feature_groups_,
            self.n_features_in_,
        )
        threshold = 1.0 if self.max_second_eigenvalue == "auto" else float(
            self.max_second_eigenvalue
        )
        self.cluster_model_: ClusterModel = cluster_variables(
            representative_matrix,
            max_second_eigenvalue=threshold,
            max_clusters=self.max_clusters,
            quality=self.quality,
            feature_names=list(self.feature_names_in_),
        )
        self._select_representatives(y)

        if self.output == "original":
            output = self._select_original(X)
        else:
            output = encoded[:, self.selected_encoded_indices_]
        if return_training_output:
            return output
        return self

    def _select_representatives(self, y: Any | None) -> None:
        table = self.cluster_model_.feature_table.copy()
        quality = self.preprocessor_.original_feature_quality_.copy()
        if np.allclose(quality, quality[0] if quality.size else 0.0):
            quality_rank = np.zeros_like(quality)
        else:
            order = np.argsort(np.argsort(quality))
            quality_rank = order / max(len(order) - 1, 1)

        weight = self._resolve_supervised_weight(y)
        table["predictive_quality"] = quality[table["feature_index"].to_numpy(dtype=int)]
        table["predictive_rank"] = quality_rank[table["feature_index"].to_numpy(dtype=int)]
        structural = 1.0 / (1.0 + table["rs_ratio"].to_numpy(dtype=float))
        table["selection_score"] = (1.0 - weight) * structural + weight * table[
            "predictive_rank"
        ].to_numpy(dtype=float)

        reps = self._resolve_representatives_per_cluster()
        selected: list[int] = []
        for _, group in table.groupby("cluster", sort=True):
            chosen = group.sort_values(
                ["selection_score", "rs_ratio", "feature_index"],
                ascending=[False, True, True],
            ).head(reps)
            selected.extend(chosen["feature_index"].astype(int).tolist())
        selected = sorted(set(selected))
        if not selected and self.n_features_in_:
            selected = [int(table.sort_values("rs_ratio").iloc[0]["feature_index"])]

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
        table["selected"] = table["feature_index"].isin(selected)
        self.feature_diagnostics_ = table.sort_values(
            ["cluster", "selected", "selection_score"],
            ascending=[True, False, False],
        ).reset_index(drop=True)
        self.best_params_ = {
            "encoding": self.preprocessor_.mode_,
            "optimization": self.preprocessor_.optimization_,
            "max_second_eigenvalue": 1.0
            if self.max_second_eigenvalue == "auto"
            else float(self.max_second_eigenvalue),
            "representatives_per_cluster": reps,
            "supervised_weight": weight,
        }
        self.diagnostics_ = {
            "n_input_features": int(self.n_features_in_),
            "n_encoded_features": int(len(encoded_names)),
            "n_clusters": int(len(self.cluster_model_.clusters)),
            "n_selected_original_features": int(len(self.selected_feature_indices_)),
            "n_selected_encoded_features": int(len(self.selected_encoded_indices_)),
            "target_type": self.preprocessor_.target_type_,
            "encoding_mode": self.preprocessor_.mode_,
            "output": self.output,
        }

    @staticmethod
    def _collapse_groups(
        encoded: np.ndarray, groups: np.ndarray, n_groups: int
    ) -> np.ndarray:
        columns: list[np.ndarray] = []
        for group_id in range(n_groups):
            idx = np.flatnonzero(groups == group_id)
            block = np.asarray(encoded[:, idx], dtype=np.float64)
            if block.shape[1] == 1:
                columns.append(block[:, 0])
                continue
            centered = block - block.mean(axis=0)
            scale = block.std(axis=0)
            scale = np.where(scale > _EPS, scale, 1.0)
            standardized = centered / scale
            try:
                _, _, vt = np.linalg.svd(standardized, full_matrices=False)
                score = standardized @ vt[0]
            except np.linalg.LinAlgError:
                score = standardized.mean(axis=1)
            columns.append(score)
        return np.column_stack(columns) if columns else np.empty((encoded.shape[0], 0))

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

    def _resolve_supervised_weight(self, y: Any | None) -> float:
        if self.supervised_weight == "auto":
            return 0.0 if y is None else 0.35
        value = float(self.supervised_weight)
        if not 0.0 <= value <= 1.0:
            raise ValueError("supervised_weight must be in [0, 1] or 'auto'.")
        return value

    def _resolve_representatives_per_cluster(self) -> int:
        if self.representatives_per_cluster == "auto":
            return 1
        value = int(self.representatives_per_cluster)
        if value < 1:
            raise ValueError("representatives_per_cluster must be positive or 'auto'.")
        return value

    def _validate_params(self) -> None:
        if self.output not in {"encoded", "original"}:
            raise ValueError("output must be 'encoded' or 'original'.")
        if self.quality not in {"fast", "balanced", "exact"}:
            raise ValueError("quality must be 'fast', 'balanced', or 'exact'.")
        if self.max_second_eigenvalue != "auto" and float(self.max_second_eigenvalue) <= 0:
            raise ValueError("max_second_eigenvalue must be positive or 'auto'.")
