"""Shared data handling for the mixed-data encoder."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_is_fitted

from ._native_kernels import _categorical_mapping, assign_mapped_codes
from ._native_kernels import numeric_codes as _numeric_codes
from ._preprocessing_types import _MISSING, _RARE, _VALUE_PREFIX, _FeatureState


class _CommonMixin:
    def _to_frame(self, X: Any, *, fitting: bool) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            frame = X
        else:
            array = np.asarray(X)
            if array.ndim != 2:
                raise ValueError('X must be a two-dimensional array or DataFrame.')
            if fitting:
                columns = [f'x{i}' for i in range(array.shape[1])]
            else:
                check_is_fitted(self, 'feature_names_in_')
                if array.shape[1] != len(self.feature_names_in_):
                    raise ValueError(f'X has {array.shape[1]} columns; expected {len(self.feature_names_in_)}.')
                columns = list(self.feature_names_in_)
            frame = pd.DataFrame(array, columns=columns)
        if fitting:
            if frame.columns.duplicated().any():
                duplicates = frame.columns[frame.columns.duplicated()].tolist()
                raise ValueError(f'Duplicate column names are not supported: {duplicates}')
            return frame
        if frame.shape[1] != len(self.feature_names_in_):
            raise ValueError(f'X has {frame.shape[1]} columns; expected {len(self.feature_names_in_)}.')
        missing = [name for name in self.feature_names_in_ if name not in frame.columns]
        if missing:
            raise ValueError(f'X is missing fitted columns: {missing}')
        return frame.loc[:, self.feature_names_in_]

    def _prepare_target(self, y: Any | None, n_samples: int) -> dict[str, Any]:
        if y is None:
            if self.encoding not in {'auto', 'unsupervised'}:
                raise ValueError(f'encoding={self.encoding!r} requires y.')
            return {'mode': 'unsupervised', 'target_type': 'none', 'values': None}
        values = np.asarray(y)
        if values.ndim not in {1, 2} or values.shape[0] != n_samples:
            raise ValueError(
                'y must be one- or two-dimensional and have the same number of rows as X.'
            )
        if values.ndim == 2 and values.shape[1] == 0:
            raise ValueError('y must contain at least one target column.')
        if pd.isna(values).any():
            raise ValueError('Missing target values are not supported; filter or impute y first.')
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        target_type = type_of_target(values)
        requested = self.encoding
        if target_type == 'binary':
            classes = np.unique(values)
            positive = self.positive_label if self.positive_label is not None else classes[-1]
            if positive not in classes:
                raise ValueError(f'positive_label={positive!r} is not present in y.')
            encoded = (values == positive).astype(np.int8)
            mode = 'woe' if requested == 'auto' else requested
            if mode not in {'woe', 'target'}:
                raise ValueError("Binary y supports encoding='auto', 'woe', or 'target'.")
            return {'mode': mode, 'target_type': 'binary', 'values': encoded, 'classes': classes, 'positive_label': positive}
        if target_type == 'multiclass':
            classes, encoded = np.unique(values, return_inverse=True)
            mode = 'multiclass_woe' if requested == 'auto' else requested
            if mode != 'multiclass_woe':
                raise ValueError(
                    "Multiclass y supports encoding='auto' or 'multiclass_woe'."
                )
            return {'mode': mode, 'target_type': 'multiclass', 'values': encoded.astype(np.int32), 'classes': classes}
        if target_type in {'continuous', 'continuous-multioutput'}:
            if target_type == 'continuous-multioutput':
                warnings.warn('Multioutput regression is reduced to its first target in this alpha release.', RuntimeWarning, stacklevel=2)
                values = values[:, 0]
            mode = 'target_mean' if requested == 'auto' else requested
            if mode not in {'target', 'target_mean'}:
                raise ValueError("Continuous y supports encoding='auto', 'target', or 'target_mean'.")
            return {'mode': mode, 'target_type': 'continuous', 'values': values.astype(np.float64), 'classes': None}
        warnings.warn(f'Unsupported target type {target_type!r}; falling back to unsupervised encoding.', RuntimeWarning, stacklevel=2)
        return {'mode': 'unsupervised', 'target_type': target_type, 'values': None}

    def _make_fold_ids(self, y: np.ndarray | None, target_type: str, n_samples: int) -> np.ndarray | None:
        if y is None:
            return None
        requested = max(2, int(self.cv))
        if target_type in {'binary', 'multiclass'}:
            counts = np.bincount(np.asarray(y, dtype=np.int64))
            folds = min(requested, int(counts.min()))
            if folds < 2:
                raise ValueError('Each target class needs at least two observations for cross-fitting.')
            splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.random_state)
            splits = splitter.split(np.zeros(n_samples), y)
        else:
            folds = min(requested, n_samples)
            if folds < 2:
                raise ValueError('At least two observations are required for cross-fitting.')
            splitter = KFold(n_splits=folds, shuffle=True, random_state=self.random_state)
            splits = splitter.split(np.zeros(n_samples))
        fold_ids = np.empty(n_samples, dtype=np.int32)
        for fold, (_, validation) in enumerate(splits):
            fold_ids[validation] = fold
        return fold_ids

    def _infer_feature_kinds(self, frame: pd.DataFrame) -> dict[str, str]:
        categorical_overrides = self._resolve_feature_overrides(self.categorical_features, frame.columns)
        numerical_overrides = self._resolve_feature_overrides(self.numerical_features, frame.columns)
        overlap = categorical_overrides & numerical_overrides
        if overlap:
            raise ValueError(f'Features cannot be both categorical and numerical: {sorted(overlap)}')
        result: dict[str, str] = {}
        n_samples = max(len(frame), 1)
        for name in frame.columns:
            if name in categorical_overrides:
                result[name] = 'categorical'
                continue
            if name in numerical_overrides:
                result[name] = 'numerical'
                continue
            series = frame[name]
            dtype = series.dtype
            if pd.api.types.is_datetime64_any_dtype(dtype):
                result[name] = 'datetime'
            elif pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
                result[name] = 'categorical'
            elif pd.api.types.is_numeric_dtype(dtype):
                if self._integer_should_be_categorical(series, n_samples):
                    result[name] = 'categorical'
                else:
                    result[name] = 'numerical'
            else:
                result[name] = 'categorical'
        return result

    def _integer_should_be_categorical(self, series: pd.Series, n_samples: int) -> bool:
        if self.integer_as_categorical is False:
            return False
        if self.integer_as_categorical is True:
            return pd.api.types.is_integer_dtype(series.dtype)
        if self.integer_as_categorical != 'auto':
            raise ValueError("integer_as_categorical must be True, False, or 'auto'.")
        if not pd.api.types.is_integer_dtype(series.dtype):
            return False
        unique = int(series.nunique(dropna=True))
        threshold = min(32, max(8, int(np.sqrt(n_samples))))
        return unique <= threshold and unique / n_samples <= 0.02

    @staticmethod
    def _resolve_feature_overrides(values: list[str | int] | None, columns: pd.Index) -> set[Any]:
        if not values:
            return set()
        resolved: set[Any] = set()
        for value in values:
            if isinstance(value, (int, np.integer)):
                resolved.add(columns[int(value)])
            else:
                resolved.add(value)
        return resolved

    def _numeric_values(self, series: pd.Series, kind: str) -> np.ndarray:
        if kind == 'datetime':
            converted = pd.to_datetime(series, errors='coerce')
            values = converted.astype('int64', copy=False).to_numpy(dtype=np.float64)
            values[converted.isna().to_numpy()] = np.nan
            values /= 86400000000000.0
            return values
        return pd.to_numeric(series, errors='coerce').to_numpy(dtype=np.float64)

    def _candidate_bin_counts_from_finite(self, finite: np.ndarray) -> list[int]:
        if finite.size == 0:
            return [1]
        if float(np.min(finite)) == float(np.max(finite)):
            return [1]
        if isinstance(self.max_bins, (int, np.integer)):
            return [max(2, int(self.max_bins))]
        heuristic = max(4, min(20, int(round(np.log2(max(finite.size, 2))))))
        if self.optimization_ == 'fast':
            return [heuristic]
        if self.optimization_ == 'balanced':
            candidates = [4, 8, 12, 20]
        else:
            candidates = [3, 4, 6, 8, 12, 16, 20, 32]
        candidates.append(heuristic)
        return sorted({max(2, value) for value in candidates})

    def _optimal_candidate_bin_counts_from_finite(
        self,
        finite: np.ndarray,
    ) -> list[int]:
        if finite.size == 0:
            return [1]
        if float(np.min(finite)) == float(np.max(finite)):
            return [1]
        if isinstance(self.max_bins, (int, np.integer)):
            return [max(2, int(self.max_bins))]
        heuristic = max(4, min(20, int(round(np.log2(max(finite.size, 2))))))
        if self.optimization_ == 'fast':
            candidates = [3, 4, 6]
        elif self.optimization_ == 'balanced':
            candidates = [3, 4, 6, 8]
        else:
            candidates = [2, 3, 4, 5, 6, 8]
        upper = max(2, min(int(self.prebin_count), int(finite.size), 8))
        return sorted({max(2, min(int(value), upper)) for value in candidates})
    def _candidate_bin_counts(self, values: np.ndarray) -> list[int]:
        finite = values[np.isfinite(values)]
        return self._candidate_bin_counts_from_finite(finite)

    def _make_numeric_codes(
        self,
        values: np.ndarray,
        requested_bins: int,
        *,
        finite: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int, int | None]:
        return _numeric_codes(
            values,
            requested_bins,
            tuning_sample_size=self.tuning_sample_size,
            random_state=self.random_state,
            finite=finite,
        )

    @staticmethod
    def _normalize_categorical(series: pd.Series) -> pd.Series:
        values = series.astype('string')
        # Prefix every observed literal so user values can never collide with
        # the internal missing/rare sentinels.
        return (_VALUE_PREFIX + values).fillna(_MISSING)

    def _try_fast_categorical_codes(
        self,
        series: pd.Series,
    ) -> tuple[np.ndarray, dict[str, int], int, int, int] | None:
        """Use pandas categorical codes when no pooling/truncation is required.

        The fallback path remains authoritative for rare-category pooling,
        high-cardinality truncation, or string-normalization collisions.
        """
        if not isinstance(series.dtype, pd.CategoricalDtype):
            return None

        raw_codes = series.cat.codes.to_numpy(dtype=np.int32, copy=False)
        categories = series.cat.categories
        if len(categories) == 0:
            return None

        observed_mask = raw_codes >= 0
        observed_codes = raw_codes[observed_mask]
        counts = np.bincount(
            observed_codes,
            minlength=len(categories),
        ).astype(np.int64, copy=False)
        present_codes = np.flatnonzero(counts > 0)
        missing_count = int((~observed_mask).sum())
        minimum = max(
            int(self.min_category_count),
            int(np.ceil(float(self.rare_category_fraction) * len(series))),
        )

        # If any observed level would be pooled, use the reference path.
        if present_codes.size and np.any(counts[present_codes] < minimum):
            return None

        explicit_levels = int(present_codes.size) + int(missing_count > 0)
        max_explicit = max(1, int(self.max_categories) - 1)
        if explicit_levels > max_explicit:
            return None

        category_values = pd.Series(
            categories.take(present_codes),
            dtype="object",
        ).astype("string")
        labels = (_VALUE_PREFIX + category_values).to_numpy(dtype=object)
        if len(set(labels.tolist())) != len(labels):
            return None

        first = np.full(len(categories), len(series), dtype=np.int64)
        if observed_codes.size:
            positions = np.flatnonzero(observed_mask)
            np.minimum.at(first, observed_codes, positions)

        entries: list[tuple[str, int, int, int | None]] = [
            (
                str(label),
                int(counts[int(code)]),
                int(first[int(code)]),
                int(code),
            )
            for code, label in zip(present_codes, labels, strict=True)
        ]
        if missing_count:
            missing_first = int(np.flatnonzero(~observed_mask)[0])
            entries.append((_MISSING, missing_count, missing_first, None))
        entries.sort(key=lambda item: (-item[1], item[2]))

        mapping = {
            label: index
            for index, (label, _, _, _) in enumerate(entries)
        }
        lookup = np.full(len(categories), -1, dtype=np.int32)
        missing_code = -1
        for index, (_, _, _, raw_code) in enumerate(entries):
            if raw_code is None:
                missing_code = index
            else:
                lookup[int(raw_code)] = index

        codes = np.empty(len(series), dtype=np.int32)
        if observed_mask.any():
            codes[observed_mask] = lookup[raw_codes[observed_mask]]
        if (~observed_mask).any():
            codes[~observed_mask] = missing_code

        return (
            codes,
            mapping,
            len(mapping),
            int(present_codes.size),
            missing_count,
        )

    def _make_categorical_codes_from_normalized(
        self,
        normalized: pd.Series,
    ) -> tuple[np.ndarray, dict[str, int], int]:
        mapping = _categorical_mapping(
            normalized,
            min_category_count=self.min_category_count,
            rare_category_fraction=self.rare_category_fraction,
            max_categories=self.max_categories,
            n_rows=len(normalized),
        )
        codes = assign_mapped_codes(normalized, mapping)
        return (codes, mapping, len(mapping))

    def _make_categorical_codes(self, series: pd.Series) -> tuple[np.ndarray, dict[str, int], int]:
        normalized = self._normalize_categorical(series)
        return self._make_categorical_codes_from_normalized(normalized)

    @staticmethod
    def _categorical_transform_codes(
        series: pd.Series,
        mapping: dict[str, int],
        *,
        prefixed: bool,
    ) -> np.ndarray | None:
        """Map pandas categorical rows through a tiny category-level LUT."""
        if not isinstance(series.dtype, pd.CategoricalDtype):
            return None

        raw_codes = series.cat.codes.to_numpy(dtype=np.int32, copy=False)
        categories = pd.Series(
            series.cat.categories,
            dtype="object",
        ).astype("string")
        if prefixed:
            labels = (_VALUE_PREFIX + categories).to_numpy(dtype=object)
        else:
            labels = categories.to_numpy(dtype=object)

        rare_code = int(mapping.get(_RARE, -1))
        lookup = np.fromiter(
            (int(mapping.get(str(label), rare_code)) for label in labels),
            dtype=np.int32,
            count=len(labels),
        )
        output = np.empty(len(series), dtype=np.int32)
        observed = raw_codes >= 0
        if observed.any():
            output[observed] = lookup[raw_codes[observed]]
        if (~observed).any():
            output[~observed] = int(mapping.get(_MISSING, -1))
        return output

    def _transform_feature(self, series: pd.Series, state: _FeatureState) -> np.ndarray:
        if state.mode == 'robust':
            values = self._numeric_values(series, state.kind)
            missing = ~np.isfinite(values)
            transformed = (np.where(missing, state.median, values) - float(state.median)) / float(state.scale)
            blocks = [transformed]
            if state.add_missing_indicator:
                blocks.append(missing.astype(np.float64))
            return np.column_stack(blocks)
        if state.kind in {'numerical', 'datetime'}:
            values = self._numeric_values(series, state.kind)
            edges = state.edges if state.edges is not None else np.asarray([], dtype=float)
            codes = np.searchsorted(edges, values, side='right').astype(np.int32)
            missing = ~np.isfinite(values)
            if missing.any():
                if state.missing_bin_index is None:
                    codes[missing] = -1
                else:
                    codes[missing] = state.missing_bin_index
        else:
            mapping = state.category_to_bin or {}
            # New fitted states prefix observed literals to avoid sentinel
            # collisions. Detect older alpha states and preserve compatibility.
            prefixed = bool(getattr(state, "category_values_prefixed", False))
            codes = self._categorical_transform_codes(
                series,
                mapping,
                prefixed=prefixed,
            )
            if codes is None:
                normalized = (
                    self._normalize_categorical(series)
                    if prefixed
                    else series.astype('string').fillna(_MISSING)
                )
                rare_code = mapping.get(_RARE, -1)
                mapped = normalized.map(mapping)
                if _MISSING not in mapping:
                    mapped = mapped.mask(normalized.eq(_MISSING), -1)
                codes = mapped.fillna(rare_code).to_numpy(
                    dtype=np.int32,
                    copy=False,
                )
        encoding = np.asarray(state.full_encoding, dtype=np.float64)
        unknown = np.asarray(state.unknown_encoding, dtype=np.float64)
        if encoding.ndim == 1:
            output = np.empty((len(codes), 1), dtype=np.float64)
            known = (codes >= 0) & (codes < encoding.shape[0])
            output[:, 0] = float(unknown.ravel()[0])
            output[known, 0] = encoding[codes[known]]
            return output
        output = np.tile(unknown.reshape(1, -1), (len(codes), 1))
        known = (codes >= 0) & (codes < encoding.shape[0])
        output[known] = encoding[codes[known], :]
        return output

    def _resolve_optimization(self, n_samples: int, n_features: int) -> str:
        if self.optimization in {'fast', 'balanced', 'thorough'}:
            return self.optimization
        if self.optimization != 'auto':
            raise ValueError("optimization must be 'auto', 'fast', 'balanced', or 'thorough'.")
        work = n_samples * n_features
        if n_samples >= 50_000 or work >= 2_000_000:
            return 'fast'
        if work >= 250_000:
            return 'balanced'
        return 'thorough'

    def _resolve_n_jobs(self, n_samples: int, n_features: int) -> int:
        if self.n_jobs is not None:
            return int(self.n_jobs)
        return -1 if n_samples * n_features >= 500_000 and n_features >= 8 else 1

    def _candidate_smoothing(self) -> list[float]:
        if isinstance(self.smoothing, (int, float)):
            value = float(self.smoothing)
            if value <= 0:
                raise ValueError('smoothing must be positive.')
            return [value]
        if self.smoothing != 'auto':
            raise ValueError("smoothing must be a positive number or 'auto'.")
        if self.optimization_ == 'fast':
            return [2.0]
        if self.optimization_ == 'balanced':
            return [0.5, 2.0, 10.0]
        return [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]

    def _resolve_missing_indicator(self, has_missing: bool) -> bool:
        if self.add_missing_indicators is True:
            return True
        if self.add_missing_indicators is False:
            return False
        if self.add_missing_indicators != 'auto':
            raise ValueError("add_missing_indicators must be True, False, or 'auto'.")
        return bool(has_missing)

    def _validate_params(self) -> None:
        if self.encoding not in {'auto', 'woe', 'target', 'target_mean', 'multiclass_woe', 'unsupervised'}:
            raise ValueError('Unsupported encoding mode.')
        if self.numeric_binning not in {'optimal', 'quantile'}:
            raise ValueError("numeric_binning must be 'optimal' or 'quantile'.")
        if not isinstance(self.prebin_count, (int, np.integer)) or self.prebin_count < 4:
            raise ValueError('prebin_count must be an integer of at least 4.')
        if not isinstance(self.bin_complexity_penalty, (int, float)) or self.bin_complexity_penalty < 0:
            raise ValueError('bin_complexity_penalty must be non-negative.')
        if not isinstance(self.optimal_screening_threshold, (int, float)) or self.optimal_screening_threshold < 0:
            raise ValueError('optimal_screening_threshold must be non-negative.')
        if not isinstance(self.optimal_min_bin_fraction, (int, float)) or not 0 <= self.optimal_min_bin_fraction < 1:
            raise ValueError('optimal_min_bin_fraction must be in [0, 1).')
        if not isinstance(self.optimal_min_events, (int, np.integer)) or self.optimal_min_events < 0:
            raise ValueError('optimal_min_events must be a non-negative integer.')
        if not isinstance(self.optimal_min_nonevents, (int, np.integer)) or self.optimal_min_nonevents < 0:
            raise ValueError('optimal_min_nonevents must be a non-negative integer.')
        if not (isinstance(self.max_bins, (int, np.integer)) or self.max_bins == 'auto'):
            raise ValueError("max_bins must be an integer or 'auto'.")
        if isinstance(self.max_bins, (int, np.integer)) and self.max_bins < 2:
            raise ValueError('max_bins must be at least 2.')
        if not isinstance(self.max_categories, (int, np.integer)) or self.max_categories < 2:
            raise ValueError('max_categories must be an integer of at least 2.')
        if not isinstance(self.min_category_count, (int, np.integer)) or self.min_category_count < 1:
            raise ValueError('min_category_count must be a positive integer.')
        if not 0 <= self.rare_category_fraction < 1:
            raise ValueError('rare_category_fraction must be in [0, 1).')
        if not isinstance(self.cv, (int, np.integer)) or self.cv < 2:
            raise ValueError('cv must be an integer of at least 2.')
        if (
            not isinstance(self.tuning_sample_size, (int, np.integer))
            or self.tuning_sample_size < 2
        ):
            raise ValueError('tuning_sample_size must be an integer of at least 2.')
        if self.n_jobs is not None and (
            not isinstance(self.n_jobs, (int, np.integer)) or self.n_jobs == 0
        ):
            raise ValueError('n_jobs must be a non-zero integer or None.')
        try:
            output_dtype = np.dtype(self.output_dtype)
        except (TypeError, ValueError) as error:
            raise ValueError('output_dtype must be a valid floating NumPy dtype.') from error
        if not np.issubdtype(output_dtype, np.floating):
            raise ValueError('output_dtype must be a floating NumPy dtype.')
        if self.woe_clip <= 0:
            raise ValueError('woe_clip must be positive.')
