"""Leakage-resistant preprocessing for mixed tabular data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from ._preprocessing_common import _CommonMixin
from ._preprocessing_fit import _FitMixin
from ._preprocessing_supervised import _SupervisedMixin


class MixedDataEncoder(_FitMixin, _SupervisedMixin, _CommonMixin, TransformerMixin, BaseEstimator):
    """Automatically encode numerical, categorical, datetime, and missing values.

    Binary targets use cross-fitted regularised WOE. Multiclass targets use
    one-vs-rest WOE vectors, regression uses cross-fitted smoothed target
    means, and calls without ``y`` use robust/frequency encodings.
    """

    def __init__(self, *, encoding: str='auto', max_bins: int | str='auto', max_categories: int=256, min_category_count: int=2, rare_category_fraction: float=0.005, smoothing: float | str='auto', cv: int=5, optimization: str='auto', tuning_sample_size: int=50000, categorical_features: list[str | int] | None=None, numerical_features: list[str | int] | None=None, integer_as_categorical: bool | str='auto', add_missing_indicators: bool | str='auto', positive_label: Any | None=None, woe_clip: float=8.0, n_jobs: int | None=None, random_state: int | None=42, output_dtype: str | np.dtype='float32') -> None:
        self.encoding = encoding
        self.max_bins = max_bins
        self.max_categories = max_categories
        self.min_category_count = min_category_count
        self.rare_category_fraction = rare_category_fraction
        self.smoothing = smoothing
        self.cv = cv
        self.optimization = optimization
        self.tuning_sample_size = tuning_sample_size
        self.categorical_features = categorical_features
        self.numerical_features = numerical_features
        self.integer_as_categorical = integer_as_categorical
        self.add_missing_indicators = add_missing_indicators
        self.positive_label = positive_label
        self.woe_clip = woe_clip
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.output_dtype = output_dtype

    def fit(self, X: Any, y: Any | None=None) -> MixedDataEncoder:
        self._fit_internal(X, y, return_oof=False)
        return self

    def fit_transform(self, X: Any, y: Any | None=None, **fit_params: Any) -> np.ndarray:
        del fit_params
        return self._fit_internal(X, y, return_oof=True)

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, 'feature_states_')
        return self._transform_selected(X, range(len(self.feature_states_)))

    def _transform_selected(self, X: Any, feature_indices: Any) -> np.ndarray:
        """Transform only the requested original features, in their given order.

        Each selected feature contributes all of its encoded output columns.
        This is used by the selector after it has fixed its feature set.
        """
        check_is_fitted(self, 'feature_states_')
        validate_data(self, X, reset=False, skip_check_array=True)
        frame = self._to_frame(X, fitting=False)
        blocks: list[np.ndarray] = []
        for index in feature_indices:
            state = self.feature_states_[int(index)]
            block = self._transform_feature(frame[state.name], state)
            blocks.append(block)
        if not blocks:
            return np.empty((len(frame), 0), dtype=self.output_dtype_)
        width = sum(block.shape[1] for block in blocks)
        output = np.empty((len(frame), width), dtype=self.output_dtype_)
        offset = 0
        for block in blocks:
            block_width = block.shape[1]
            output[:, offset : offset + block_width] = block
            offset += block_width
        return output

    def get_feature_names_out(self, input_features: Any | None=None) -> np.ndarray:
        del input_features
        check_is_fitted(self, 'feature_names_out_')
        return self.feature_names_out_.copy()

    def feature_diagnostics(self) -> pd.DataFrame:
        check_is_fitted(self, 'feature_states_')
        rows = []
        for state in self.feature_states_:
            data = {'feature': state.name, 'kind': state.kind, 'mode': state.mode, 'n_bins': state.n_bins, 'smoothing': state.smoothing, 'quality': state.quality, 'n_outputs': len(state.output_names)}
            if state.diagnostics:
                data.update(state.diagnostics)
            rows.append(data)
        return pd.DataFrame(rows)
