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

    def __init__(self, *, encoding: str='auto', max_bins: int | str='auto', numeric_binning: str='optimal', prebin_count: int=64, bin_complexity_penalty: float=0.0002, optimal_screening_threshold: float=0.0025, optimal_min_bin_fraction: float=0.01, optimal_min_events: int=5, optimal_min_nonevents: int=5, max_categories: int=256, min_category_count: int=2, rare_category_fraction: float=0.005, smoothing: float | str='auto', cv: int=5, optimization: str='auto', tuning_sample_size: int=50000, categorical_features: list[str | int] | None=None, numerical_features: list[str | int] | None=None, integer_as_categorical: bool | str='auto', add_missing_indicators: bool | str='auto', positive_label: Any | None=None, woe_clip: float=8.0, n_jobs: int | None=None, random_state: int | None=42, output_dtype: str | np.dtype='float32') -> None:
        self.encoding = encoding
        self.max_bins = max_bins
        self.numeric_binning = numeric_binning
        self.prebin_count = prebin_count
        self.bin_complexity_penalty = bin_complexity_penalty
        self.optimal_screening_threshold = optimal_screening_threshold
        self.optimal_min_bin_fraction = optimal_min_bin_fraction
        self.optimal_min_events = optimal_min_events
        self.optimal_min_nonevents = optimal_min_nonevents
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

    @staticmethod
    def _assemble_blocks(
        blocks: list[np.ndarray],
        n_rows: int,
        dtype: np.dtype,
    ) -> np.ndarray:
        if not blocks:
            return np.empty((n_rows, 0), dtype=dtype)
        width = sum(block.shape[1] for block in blocks)
        output = np.empty((n_rows, width), dtype=dtype)
        offset = 0
        for block in blocks:
            block_width = block.shape[1]
            output[:, offset : offset + block_width] = block
            offset += block_width
        return output

    def fit_transform_rows(
        self,
        X: Any,
        y: Any | None,
        rows: np.ndarray,
    ) -> np.ndarray:
        """Fit on all rows but materialize OOF encodings only for selected rows."""
        row_indices = np.asarray(rows, dtype=np.int64)
        return self._fit_internal(
            X,
            y,
            return_oof=True,
            output_rows=row_indices,
        )
    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, 'feature_states_')
        validate_data(self, X, reset=False, skip_check_array=True)
        frame = self._to_frame(X, fitting=False)
        blocks = [
            self._transform_feature(frame[state.name], state)
            for state in self.feature_states_
        ]
        return self._assemble_blocks(blocks, len(frame), self.output_dtype_)

    def transform_feature_indices(
        self,
        X: Any,
        feature_indices: Any,
    ) -> np.ndarray:
        """Transform only selected original feature groups.

        The output order is the supplied original-feature order, with all
        encoded columns for each selected feature kept together. This avoids
        encoding columns that a downstream selector has already discarded.
        """
        check_is_fitted(self, 'feature_states_')
        validate_data(self, X, reset=False, skip_check_array=True)
        frame = self._to_frame(X, fitting=False)
        indices = np.asarray(feature_indices, dtype=np.int64).ravel()
        if indices.size == 0:
            return np.empty((len(frame), 0), dtype=self.output_dtype_)
        if np.any(indices < 0) or np.any(indices >= len(self.feature_states_)):
            raise IndexError('feature_indices contains an out-of-range feature index.')
        if np.unique(indices).size != indices.size:
            raise ValueError('feature_indices must not contain duplicates.')
        blocks = [
            self._transform_feature(
                frame[self.feature_states_[int(index)].name],
                self.feature_states_[int(index)],
            )
            for index in indices
        ]
        return self._assemble_blocks(blocks, len(frame), self.output_dtype_)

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


    def binning_table(
        self,
        X: Any,
        y: Any,
        feature: str | int,
    ) -> pd.DataFrame:
        """Return fitted numeric-bin statistics for a binary target."""
        check_is_fitted(self, 'feature_states_')
        validate_data(self, X, reset=False, skip_check_array=True)
        frame = self._to_frame(X, fitting=False)

        if isinstance(feature, (int, np.integer)):
            feature_name = str(self.feature_names_in_[int(feature)])
        else:
            feature_name = str(feature)

        states = {str(state.name): state for state in self.feature_states_}
        if feature_name not in states:
            raise KeyError(f"Unknown fitted feature: {feature_name!r}")
        state = states[feature_name]
        if state.kind not in {'numerical', 'datetime'}:
            raise TypeError('binning_table is available for numerical/datetime features.')

        target = self._prepare_target(y, len(frame))
        if target['target_type'] != 'binary':
            raise ValueError('binning_table currently requires a binary target.')
        target_values = np.asarray(target['values'], dtype=np.int8)

        values = self._numeric_values(frame[feature_name], state.kind)
        edges = (
            np.asarray(state.edges, dtype=np.float64)
            if state.edges is not None
            else np.asarray([], dtype=np.float64)
        )
        codes = np.searchsorted(edges, values, side='right').astype(np.int32)
        missing = ~np.isfinite(values)
        if missing.any():
            if state.missing_bin_index is None:
                codes[missing] = -1
            else:
                codes[missing] = int(state.missing_bin_index)

        encoding = np.asarray(state.full_encoding, dtype=np.float64)
        finite_bins = len(edges) + 1
        rows: list[dict[str, Any]] = []

        for bin_index in range(finite_bins):
            mask = codes == bin_index
            count = int(mask.sum())
            events = int(target_values[mask].sum())
            lower = float('-inf') if bin_index == 0 else float(edges[bin_index - 1])
            upper = float('inf') if bin_index == len(edges) else float(edges[bin_index])
            rows.append(
                {
                    'feature': feature_name,
                    'bin': int(bin_index),
                    'interval': f"[{lower:.6g}, {upper:.6g})",
                    'lower': lower,
                    'upper': upper,
                    'count': count,
                    'events': events,
                    'event_rate': float(events / count) if count else np.nan,
                    'encoded_value': (
                        float(encoding[bin_index])
                        if bin_index < len(encoding)
                        else np.nan
                    ),
                    'mode': state.mode,
                }
            )

        if state.missing_bin_index is not None:
            bin_index = int(state.missing_bin_index)
            mask = codes == bin_index
            count = int(mask.sum())
            events = int(target_values[mask].sum())
            rows.append(
                {
                    'feature': feature_name,
                    'bin': bin_index,
                    'interval': 'MISSING',
                    'lower': np.nan,
                    'upper': np.nan,
                    'count': count,
                    'events': events,
                    'event_rate': float(events / count) if count else np.nan,
                    'encoded_value': (
                        float(encoding[bin_index])
                        if bin_index < len(encoding)
                        else np.nan
                    ),
                    'mode': state.mode,
                }
            )

        table = pd.DataFrame(rows)
        if state.diagnostics:
            for key in (
                'binning_method',
                'prebins',
                'merge_steps',
                'oof_loss',
                'oof_baseline_loss',
                'oof_predictive_gain',
                'information_value',
                'selection_loss',
            ):
                if key in state.diagnostics:
                    table[key] = state.diagnostics[key]
        table['smoothing'] = float(state.smoothing)
        return table
