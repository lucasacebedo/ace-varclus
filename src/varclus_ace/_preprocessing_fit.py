"""Fit orchestration for mixed numerical and categorical data."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.utils.validation import validate_data

from ._optimal_binning import fit_binary_optimal_woe, native_optimal_available
from ._preprocessing_types import _EPS, _MISSING, _FeatureState


class _FitMixin:
    def _fit_internal(
        self,
        X: Any,
        y: Any | None,
        *,
        return_oof: bool,
        output_rows: np.ndarray | None = None,
    ) -> np.ndarray:
        self._validate_params()
        validate_data(self, X, reset=True, skip_check_array=True)
        frame = self._to_frame(X, fitting=True)
        if len(frame) == 0:
            raise ValueError("X must contain at least one training row.")
        if frame.shape[1] == 0:
            raise ValueError("X must contain at least one feature column.")
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.output_dtype_ = np.dtype(self.output_dtype)
        self._rng_ = np.random.default_rng(self.random_state)

        target = self._prepare_target(y, len(frame))
        target = self._fallback_if_cross_fitting_is_not_viable(target, len(frame))
        self.mode_ = target["mode"]
        self.requested_mode_ = target.get("requested_mode", target["mode"])
        self.fallback_reason_ = target.get("fallback_reason")
        self.target_type_ = target["target_type"]
        self.classes_ = target.get("classes")
        target_values = target.get("values")
        fold_ids = self._make_fold_ids(target_values, target["target_type"], len(frame))
        self.n_folds_ = int(fold_ids.max() + 1) if fold_ids is not None else 0

        feature_kinds = self._infer_feature_kinds(frame)
        self.feature_kinds_ = feature_kinds
        self.optimization_ = self._resolve_optimization(len(frame), frame.shape[1])
        self.n_jobs_ = self._resolve_n_jobs(len(frame), frame.shape[1])
        tasks = [
            delayed(self._fit_feature)(
                frame[name],
                name,
                feature_kinds[name],
                target_values,
                fold_ids,
                target,
                return_oof,
                output_rows,
            )
            for name in frame.columns
        ]
        results = Parallel(n_jobs=self.n_jobs_, prefer="threads")(tasks)
        self.feature_states_ = [item[0] for item in results]
        self.input_profile_ = pd.DataFrame(
            [
                {
                    "feature_index": index,
                    "feature": name,
                    **item[2],
                }
                for index, (name, item) in enumerate(zip(frame.columns, results, strict=True))
            ]
        )
        self.feature_names_out_ = np.asarray(
            [name for state in self.feature_states_ for name in state.output_names],
            dtype=object,
        )
        self.feature_groups_ = np.asarray(
            [idx for idx, state in enumerate(self.feature_states_) for _ in state.output_names],
            dtype=np.int64,
        )
        self.original_feature_quality_ = np.asarray(
            [state.quality for state in self.feature_states_],
            dtype=np.float64,
        )
        self.best_params_ = {
            "mode": self.mode_,
            "numeric_binning": self.numeric_binning,
            "prebin_count": int(self.prebin_count),
            "bin_complexity_penalty": float(self.bin_complexity_penalty),
            "optimal_screening_threshold": float(self.optimal_screening_threshold),
            "optimal_min_bin_fraction": float(self.optimal_min_bin_fraction),
            "optimal_min_events": int(self.optimal_min_events),
            "optimal_min_nonevents": int(self.optimal_min_nonevents),
            "requested_mode": self.requested_mode_,
            "fallback_reason": self.fallback_reason_,
            "optimization": self.optimization_,
            "n_jobs": self.n_jobs_,
            "cv": self.n_folds_,
            "features": {
                state.name: {
                    "kind": state.kind,
                    "n_bins": state.n_bins,
                    "smoothing": state.smoothing,
                    "mode": state.mode,
                }
                for state in self.feature_states_
            },
        }
        output_length = len(frame) if output_rows is None else int(len(output_rows))
        if not return_oof:
            return np.empty((output_length, 0), dtype=self.output_dtype_)
        blocks = [item[1] for item in results]
        if not blocks:
            return np.empty((output_length, 0), dtype=self.output_dtype_)
        width = sum(block.shape[1] for block in blocks)
        output = np.empty((output_length, width), dtype=self.output_dtype_)
        offset = 0
        for block in blocks:
            block_width = block.shape[1]
            output[:, offset : offset + block_width] = block
            offset += block_width
        return output

    def _fallback_if_cross_fitting_is_not_viable(
        self,
        target: dict[str, Any],
        n_samples: int,
    ) -> dict[str, Any]:
        if target["mode"] == "unsupervised":
            return target

        values = target.get("values")
        target_type = target["target_type"]
        reason: str | None = None
        if values is None or n_samples < 2:
            reason = "fewer than two usable target observations are available"
        elif target_type in {"binary", "multiclass"}:
            _, counts = np.unique(values, return_counts=True)
            if counts.size < 2:
                reason = "the target contains only one observed class"
            elif int(counts.min()) < 2:
                reason = "the least frequent class has fewer than two observations"
        elif target_type == "continuous":
            if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
                reason = "the continuous target contains non-finite values"
            elif float(np.var(values)) <= _EPS:
                reason = "the continuous target has no variation"

        if reason is None:
            return target

        warnings.warn(
            "Supervised encoding cannot be cross-fitted safely because "
            f"{reason}; falling back to target-free preprocessing.",
            RuntimeWarning,
            stacklevel=3,
        )
        fallback = dict(target)
        fallback["requested_mode"] = target["mode"]
        fallback["mode"] = "unsupervised"
        fallback["values"] = None
        fallback["fallback_reason"] = reason
        return fallback

    @staticmethod
    def _profile_numeric_input(
        series: pd.Series,
        kind: str,
        values: np.ndarray,
        *,
        finite_mask: np.ndarray | None = None,
        finite: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if finite_mask is None:
            finite_mask = np.isfinite(values)
        if finite is None:
            finite = values[finite_mask]
        missing = ~finite_mask
        observed = finite
        n_unique = int(pd.unique(observed).size) if observed.size else 0
        n_missing = int(missing.sum())
        n_observed = int(len(series) - n_missing)
        return {
            "input_kind": kind,
            "input_dtype": str(series.dtype),
            "n_unique": n_unique,
            "unique_ratio": float(n_unique / max(n_observed, 1)),
            "missing_rate": float(n_missing / max(len(series), 1)),
            "constant": bool(n_unique <= 1),
            "all_missing": bool(n_observed == 0),
        }

    @staticmethod
    def _profile_categorical_counts(
        series: pd.Series,
        kind: str,
        *,
        n_unique: int,
        n_missing: int,
    ) -> dict[str, Any]:
        n_observed = int(len(series) - n_missing)
        return {
            "input_kind": kind,
            "input_dtype": str(series.dtype),
            "n_unique": int(n_unique),
            "unique_ratio": float(n_unique / max(n_observed, 1)),
            "missing_rate": float(n_missing / max(len(series), 1)),
            "constant": bool(n_unique <= 1),
            "all_missing": bool(n_observed == 0),
        }

    @staticmethod
    def _profile_categorical_input(
        series: pd.Series,
        kind: str,
        normalized: pd.Series | None = None,
    ) -> dict[str, Any]:
        if normalized is None:
            missing = series.isna().to_numpy()
            observed = series.loc[~missing].astype("string")
        else:
            missing = normalized.eq(_MISSING).to_numpy()
            observed = normalized.loc[~missing]
        n_unique = int(observed.nunique(dropna=True))
        n_missing = int(missing.sum())
        return _FitMixin._profile_categorical_counts(
            series,
            kind,
            n_unique=n_unique,
            n_missing=n_missing,
        )

    def _fit_feature(
        self,
        series: pd.Series,
        name: str,
        kind: str,
        y: np.ndarray | None,
        fold_ids: np.ndarray | None,
        target: dict[str, Any],
        return_oof: bool,
        output_rows: np.ndarray | None = None,
    ) -> tuple[_FeatureState, np.ndarray, dict[str, Any]]:
        if self.mode_ == "unsupervised":
            return self._fit_unsupervised_feature(
                series,
                name,
                kind,
                return_output=return_oof,
                output_rows=output_rows,
            )
        if y is None or fold_ids is None:
            raise RuntimeError("Supervised encoding requires a target and fold assignments.")

        if kind in {"numerical", "datetime"}:
            values = self._numeric_values(series, kind)
            finite_mask = np.isfinite(values)
            finite = values[finite_mask]
            use_optimal = (
                self.numeric_binning == "optimal"
                and target["target_type"] == "binary"
                and finite.size > 1
                and float(np.min(finite)) != float(np.max(finite))
            )
            native_profile_pending = use_optimal and native_optimal_available()
            profile = (
                None
                if native_profile_pending
                else self._profile_numeric_input(
                    series,
                    kind,
                    values,
                    finite_mask=finite_mask,
                    finite=finite,
                )
            )
            screened = None
            if use_optimal and self.optimal_screening_threshold > 0:
                screening_bins = min(8, max(2, int(round(np.log2(max(finite.size, 2))))))
                codes, edges, actual_bins, missing_bin_index = self._make_numeric_codes(
                    values,
                    screening_bins,
                    finite=finite,
                )
                screen_state, screen_oof, _ = self._fit_codes(
                    codes,
                    actual_bins,
                    name,
                    kind,
                    y,
                    fold_ids,
                    target,
                    edges=edges,
                    category_to_bin=None,
                    missing_bin_index=missing_bin_index,
                    output_rows=output_rows if return_oof else None,
                )
                if float(screen_state.quality) < float(self.optimal_screening_threshold):
                    if screen_state.diagnostics is not None:
                        screen_state.diagnostics["binning_method"] = "quantile_screened"
                        screen_state.diagnostics["optimal_screened"] = True
                        screen_state.diagnostics["screening_threshold"] = float(
                            self.optimal_screening_threshold
                        )
                    screened = (screen_state, screen_oof)
                    use_optimal = False
            if screened is not None and profile is None:
                profile = self._profile_numeric_input(
                    series,
                    kind,
                    values,
                    finite_mask=finite_mask,
                    finite=finite,
                )
            if use_optimal:
                candidate_bins = self._optimal_candidate_bin_counts_from_finite(finite)
                prebin_target = max(
                    int(self.prebin_count),
                    max(candidate_bins, default=2),
                )
                result = fit_binary_optimal_woe(
                    values,
                    y,
                    fold_ids,
                    candidate_bins,
                    self._candidate_smoothing(),
                    self.woe_clip,
                    self.bin_complexity_penalty,
                    prebin_target,
                    bool((~np.isfinite(values)).any()),
                    min_bin_fraction=self.optimal_min_bin_fraction,
                    min_events=self.optimal_min_events,
                    min_nonevents=self.optimal_min_nonevents,
                    mode="woe" if self.mode_ == "woe" else "target",
                    output_rows=output_rows if return_oof else None,
                )
                if profile is None:
                    result_unique = result.get("n_unique")
                    n_unique = (
                        int(result_unique)
                        if result_unique is not None
                        else int(pd.unique(finite).size)
                    )
                    n_missing = int(
                        result.get(
                            "n_missing",
                            int((~finite_mask).sum()),
                        )
                    )
                    n_observed = int(len(series) - n_missing)
                    profile = {
                        "input_kind": kind,
                        "input_dtype": str(series.dtype),
                        "n_unique": n_unique,
                        "unique_ratio": float(
                            n_unique / max(n_observed, 1)
                        ),
                        "missing_rate": float(
                            n_missing / max(len(series), 1)
                        ),
                        "constant": bool(n_unique <= 1),
                        "all_missing": bool(n_observed == 0),
                    }
                mode = "woe" if self.mode_ == "woe" else "target"
                state = _FeatureState(
                    name=name,
                    kind=kind,
                    mode=mode,
                    n_bins=int(result["n_bins"]),
                    output_names=(f"{name}__{mode}",),
                    quality=float(result["quality"]),
                    smoothing=float(result["alpha"]),
                    edges=np.asarray(result["edges"], dtype=np.float64),
                    category_to_bin=None,
                    full_encoding=np.asarray(
                        result["full_encoding"],
                        dtype=np.float64,
                    ),
                    unknown_encoding=np.asarray(
                        result["unknown_encoding"],
                        dtype=np.float64,
                    ),
                    missing_bin_index=result["missing_bin_index"],
                    diagnostics={
                        "oof_loss": float(result["loss"]),
                        "oof_baseline_loss": float(
                            result["baseline_loss"]
                        ),
                        "oof_predictive_gain": float(result["quality"]),
                        "oof_auc": float(result.get("oof_auc", np.nan)),
                        "oof_gini": float(result.get("oof_gini", np.nan)),
                        "information_value": float(
                            result["information_value"]
                        ),
                        "missing_bin": bool(
                            result["missing_bin_index"] is not None
                        ),
                        "binning_method": "optimal_merge_oof",
                        "prebins": int(result["prebins"]),
                        "merge_steps": int(result["merge_steps"]),
                        "fold_prebins_min": int(
                            result["fold_prebins_min"]
                        ),
                        "fold_prebins_max": int(
                            result["fold_prebins_max"]
                        ),
                        "candidate_bins": tuple(
                            int(value)
                            for value in result["candidate_bins"]
                        ),
                        "selection_loss": float(
                            result["selection_loss"]
                        ),
                        "optimal_screened": False,
                        "screening_threshold": float(self.optimal_screening_threshold),
                        "min_bin_fraction": float(result["min_bin_fraction"]),
                        "min_events": int(result["min_events"]),
                        "min_nonevents": int(result["min_nonevents"]),
                        "guardrails_relaxed": bool(
                            result.get("guardrails_relaxed", False)
                        ),
                        "binning_trend": str(result.get("trend", "none")),
                        "binning_engine": str(
                            result.get("engine", "python_reference")
                        ),
                        "prebin_strategy": str(
                            result.get("prebin_strategy", "python_reference")
                        ),
                        "native_error": result.get("native_error"),
                    },
                )
                oof = np.asarray(result["oof"], dtype=np.float64)
                if oof.ndim == 1:
                    oof = oof[:, None]
            elif screened is not None:
                state, oof = screened
                if oof.ndim == 1:
                    oof = oof[:, None]
            else:
                candidate_bins = self._candidate_bin_counts_from_finite(finite)
                best: tuple[float, _FeatureState, np.ndarray] | None = None
                for n_bins in candidate_bins:
                    codes, edges, actual_bins, missing_bin_index = (
                        self._make_numeric_codes(
                            values,
                            n_bins,
                            finite=finite,
                        )
                    )
                    state, oof, objective = self._fit_codes(
                        codes,
                        actual_bins,
                        name,
                        kind,
                        y,
                        fold_ids,
                        target,
                        edges=edges,
                        category_to_bin=None,
                        missing_bin_index=missing_bin_index,
                        output_rows=output_rows if return_oof else None,
                    )
                    objective += self.bin_complexity_penalty * actual_bins
                    if state.diagnostics is not None:
                        state.diagnostics["binning_method"] = "quantile"
                    if best is None or objective < best[0]:
                        best = (objective, state, oof)
                assert best is not None
                state, oof = best[1], best[2]
        else:
            fast = self._try_fast_categorical_codes(series)
            if fast is None:
                normalized = self._normalize_categorical(series)
                profile = self._profile_categorical_input(
                    series,
                    kind,
                    normalized,
                )
                codes, mapping, actual_bins = (
                    self._make_categorical_codes_from_normalized(normalized)
                )
            else:
                codes, mapping, actual_bins, n_unique, n_missing = fast
                profile = self._profile_categorical_counts(
                    series,
                    kind,
                    n_unique=n_unique,
                    n_missing=n_missing,
                )
            state, oof, _ = self._fit_codes(
                codes,
                actual_bins,
                name,
                kind,
                y,
                fold_ids,
                target,
                edges=None,
                category_to_bin=mapping,
                missing_bin_index=None,
                output_rows=output_rows if return_oof else None,
            )

        if return_oof:
            return state, oof, profile
        return (
            state,
            np.empty((len(series), 0), dtype=self.output_dtype_),
            profile,
        )

    def _fit_unsupervised_feature(
        self,
        series: pd.Series,
        name: str,
        kind: str,
        *,
        return_output: bool,
        output_rows: np.ndarray | None = None,
    ) -> tuple[_FeatureState, np.ndarray, dict[str, Any]]:
        if kind in {"numerical", "datetime"}:
            values = self._numeric_values(series, kind)
            finite_mask = np.isfinite(values)
            finite = values[finite_mask]
            profile = self._profile_numeric_input(
                series,
                kind,
                values,
                finite_mask=finite_mask,
                finite=finite,
            )
            median = float(np.median(finite)) if finite.size else 0.0
            q25, q75 = (
                np.quantile(finite, [0.25, 0.75])
                if finite.size
                else np.asarray([0.0, 1.0])
            )
            scale = float(q75 - q25)
            if not np.isfinite(scale) or scale <= _EPS:
                scale = float(np.std(finite)) if finite.size else 1.0
            if not np.isfinite(scale) or scale <= _EPS:
                scale = 1.0
            missing = ~np.isfinite(values)
            transformed = (np.where(missing, median, values) - median) / scale
            add_indicator = self._resolve_missing_indicator(missing.any())
            blocks = [transformed]
            names = [f"{name}__robust"]
            if add_indicator:
                blocks.append(missing.astype(np.float64))
                names.append(f"{name}__missing")
            if return_output:
                output = np.column_stack(blocks)
                if output_rows is not None:
                    output = output[output_rows]
            else:
                output = np.empty(
                    (len(series) if output_rows is None else int(len(output_rows)), 0),
                    dtype=self.output_dtype_,
                )
            quality = float(np.var(transformed))
            state = _FeatureState(
                name=name,
                kind=kind,
                mode="robust",
                n_bins=1,
                output_names=tuple(names),
                quality=quality,
                smoothing=0.0,
                median=median,
                scale=scale,
                add_missing_indicator=add_indicator,
                diagnostics={"missing_rate": float(missing.mean())},
            )
            return state, output, profile

        fast = self._try_fast_categorical_codes(series)
        if fast is None:
            normalized = self._normalize_categorical(series)
            profile = self._profile_categorical_input(series, kind, normalized)
            codes, mapping, n_bins = self._make_categorical_codes_from_normalized(
                normalized
            )
        else:
            codes, mapping, n_bins, n_unique, n_missing = fast
            profile = self._profile_categorical_counts(
                series,
                kind,
                n_unique=n_unique,
                n_missing=n_missing,
            )
        counts = np.bincount(codes, minlength=n_bins).astype(np.float64)
        frequencies = (counts + 1.0) / (counts.sum() + n_bins)
        log_frequency = np.log(frequencies)
        if return_output:
            output = log_frequency[codes][:, None]
            if output_rows is not None:
                output = output[output_rows]
        else:
            output = np.empty(
                (len(series) if output_rows is None else int(len(output_rows)), 0),
                dtype=self.output_dtype_,
            )
        entropy = -float(
            np.sum(frequencies * np.log(np.clip(frequencies, _EPS, 1.0)))
        )
        state = _FeatureState(
            name=name,
            kind="categorical",
            mode="frequency",
            n_bins=n_bins,
            output_names=(f"{name}__log_frequency",),
            quality=entropy,
            smoothing=1.0,
            category_to_bin=mapping,
            category_values_prefixed=True,
            full_encoding=log_frequency,
            unknown_encoding=np.asarray([np.log(1.0 / (counts.sum() + n_bins))]),
            diagnostics={"missing_bin": _MISSING in mapping},
        )
        return state, output, profile
