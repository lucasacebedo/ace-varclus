"""Vectorised supervised encoders based on fold sufficient statistics."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from . import _native
except ImportError:
    _native = None

from ._preprocessing_types import _EPS, _MISSING, _FeatureState


class _SupervisedMixin:
    def _fit_codes(
        self,
        codes: np.ndarray,
        n_bins: int,
        name: str,
        kind: str,
        y: np.ndarray,
        fold_ids: np.ndarray,
        target: dict[str, Any],
        *,
        edges: np.ndarray | None,
        category_to_bin: dict[str, int] | None,
        missing_bin_index: int | None,
        output_rows: np.ndarray | None = None,
    ) -> tuple[_FeatureState, np.ndarray, float]:
        alphas = self._candidate_smoothing()
        if target["target_type"] == "binary":
            best = self._fit_binary_codes(
                codes, n_bins, y, fold_ids, alphas, output_rows=output_rows
            )
            mode = "woe" if self.mode_ == "woe" else "target"
            output_names = (f"{name}__{mode}",)
        elif target["target_type"] == "multiclass":
            best = self._fit_multiclass_codes(
                codes,
                n_bins,
                y,
                fold_ids,
                len(target["classes"]),
                alphas,
                output_rows=output_rows,
            )
            output_names = tuple(f"{name}__woe_{value}" for value in target["classes"])
            mode = "multiclass_woe"
        else:
            best = self._fit_regression_codes(
                codes, n_bins, y, fold_ids, alphas, output_rows=output_rows
            )
            output_names = (f"{name}__target_mean",)
            mode = "target_mean"

        diagnostics: dict[str, Any] = {
            "oof_loss": float(best["loss"]),
            "oof_baseline_loss": float(best["baseline_loss"]),
            "oof_predictive_gain": float(best["quality"]),
            "missing_bin": bool(
                missing_bin_index is not None
                or (category_to_bin is not None and _MISSING in category_to_bin)
            ),
        }
        for metric in ("information_value", "mutual_information", "raw_loss"):
            if metric in best:
                diagnostics[metric] = float(best[metric])
        diagnostics["native_supervised_encoding"] = bool(best.get("native", False))

        state = _FeatureState(
            name=name,
            kind=kind,
            mode=mode,
            n_bins=n_bins,
            output_names=output_names,
            quality=float(best["quality"]),
            smoothing=float(best["alpha"]),
            edges=edges,
            category_to_bin=category_to_bin,
            full_encoding=np.asarray(best["full_encoding"], dtype=np.float64),
            unknown_encoding=np.asarray(best["unknown_encoding"], dtype=np.float64),
            missing_bin_index=missing_bin_index,
            category_values_prefixed=category_to_bin is not None,
            diagnostics=diagnostics,
        )
        oof = np.asarray(best["oof"], dtype=np.float64)
        if oof.ndim == 1:
            oof = oof[:, None]
        return state, oof, float(best.get("selection_loss", best["loss"]))

    @staticmethod
    def _materialize_rows(
        maps: np.ndarray,
        fold_ids: np.ndarray,
        codes: np.ndarray,
        output_rows: np.ndarray | None,
    ) -> np.ndarray:
        rows = (
            np.arange(len(codes), dtype=np.int64)
            if output_rows is None
            else np.asarray(output_rows, dtype=np.int64)
        )
        return maps[fold_ids[rows], codes[rows]]

    def _fit_binary_codes(
        self,
        codes: np.ndarray,
        n_bins: int,
        y: np.ndarray,
        fold_ids: np.ndarray,
        alphas: list[float],
        *,
        output_rows: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if _native is not None and hasattr(_native, "supervised_binary_codes"):
            try:
                native = dict(
                    _native.supervised_binary_codes(
                        np.ascontiguousarray(codes, dtype=np.int32),
                        np.ascontiguousarray(y, dtype=np.int8),
                        np.ascontiguousarray(fold_ids, dtype=np.int32),
                        int(n_bins),
                        [float(value) for value in alphas],
                        float(self.woe_clip),
                        mode_target=(self.mode_ == "target"),
                    )
                )
                rows = (
                    np.arange(len(codes), dtype=np.int64)
                    if output_rows is None
                    else np.asarray(output_rows, dtype=np.int64)
                )
                native["oof"] = np.asarray(native["oof"], dtype=np.float64)[rows]
                native["full_encoding"] = np.asarray(
                    native["full_encoding"], dtype=np.float64
                )
                native["unknown_encoding"] = np.asarray(
                    native["unknown_encoding"], dtype=np.float64
                )
                native["native"] = True
                return native
            except Exception:
                pass

        n_folds = int(fold_ids.max() + 1)
        flat = fold_ids.astype(np.int64) * n_bins + codes
        fold_event = np.bincount(
            flat,
            weights=y,
            minlength=n_folds * n_bins,
        ).reshape(n_folds, n_bins)
        fold_total = np.bincount(
            flat,
            minlength=n_folds * n_bins,
        ).reshape(n_folds, n_bins)
        fold_nonevent = fold_total - fold_event
        full_event = fold_event.sum(axis=0)
        full_nonevent = fold_nonevent.sum(axis=0)
        full_total = full_event + full_nonevent
        heldout_event = fold_event.sum(axis=1)
        heldout_nonevent = fold_nonevent.sum(axis=1)
        n_rows = max(int(len(y)), 1)
        best: dict[str, Any] | None = None

        for alpha in alphas:
            train_event = full_event[None, :] - fold_event
            train_nonevent = full_nonevent[None, :] - fold_nonevent
            train_total = train_event + train_nonevent
            total_event = train_event.sum(axis=1)
            total_nonevent = train_nonevent.sum(axis=1)
            total_train = total_event + total_nonevent
            priors = (total_event + alpha) / (total_train + 2.0 * alpha)
            prior_clip = np.clip(priors, _EPS, 1.0 - _EPS)
            baseline_loss = -float(
                np.sum(
                    heldout_event * np.log(prior_clip)
                    + heldout_nonevent * np.log(1.0 - prior_clip)
                )
                / n_rows
            )

            information_value = 0.0
            if self.mode_ == "target":
                maps = (train_event + alpha * priors[:, None]) / (
                    train_total + alpha
                )
                probabilities = np.clip(maps, _EPS, 1.0 - _EPS)
                global_prior = float(
                    (full_event.sum() + alpha)
                    / (full_total.sum() + 2.0 * alpha)
                )
                full_map = (full_event + alpha * global_prior) / (
                    full_total + alpha
                )
                unknown = np.asarray([global_prior])
            else:
                event_dist = (train_event + alpha) / (
                    total_event[:, None] + alpha * n_bins
                )
                nonevent_dist = (train_nonevent + alpha) / (
                    total_nonevent[:, None] + alpha * n_bins
                )
                maps = np.clip(
                    np.log(event_dist / nonevent_dist),
                    -self.woe_clip,
                    self.woe_clip,
                )
                maps = np.where(train_total > 0, maps, 0.0)
                logits = np.log(prior_clip / (1.0 - prior_clip))[:, None] + maps
                probabilities = 1.0 / (
                    1.0 + np.exp(-np.clip(logits, -35.0, 35.0))
                )
                total_event_full = full_event.sum()
                total_nonevent_full = full_nonevent.sum()
                event_full_dist = (full_event + alpha) / (
                    total_event_full + alpha * n_bins
                )
                nonevent_full_dist = (full_nonevent + alpha) / (
                    total_nonevent_full + alpha * n_bins
                )
                full_map = np.clip(
                    np.log(event_full_dist / nonevent_full_dist),
                    -self.woe_clip,
                    self.woe_clip,
                )
                full_map = np.where(full_total > 0, full_map, 0.0)
                information_value = max(
                    float(
                        np.sum(
                            (event_full_dist - nonevent_full_dist) * full_map
                        )
                    ),
                    0.0,
                )
                unknown = np.asarray([0.0])

            probabilities = np.clip(probabilities, _EPS, 1.0 - _EPS)
            loss = -float(
                np.sum(
                    fold_event * np.log(probabilities)
                    + fold_nonevent * np.log(1.0 - probabilities)
                )
                / n_rows
            )
            quality = max(0.0, 1.0 - loss / max(baseline_loss, _EPS))
            candidate = {
                "alpha": alpha,
                "maps": maps,
                "full_encoding": full_map,
                "unknown_encoding": unknown,
                "loss": loss,
                "baseline_loss": baseline_loss,
                "quality": quality,
                "information_value": information_value,
            }
            if best is None or candidate["loss"] < best["loss"]:
                best = candidate

        assert best is not None
        best["oof"] = self._materialize_rows(
            np.asarray(best.pop("maps")),
            fold_ids,
            codes,
            output_rows,
        )
        return best

    def _fit_regression_codes(
        self,
        codes: np.ndarray,
        n_bins: int,
        y: np.ndarray,
        fold_ids: np.ndarray,
        alphas: list[float],
        *,
        output_rows: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if _native is not None and hasattr(_native, "supervised_regression_codes"):
            try:
                native = dict(
                    _native.supervised_regression_codes(
                        np.ascontiguousarray(codes, dtype=np.int32),
                        np.ascontiguousarray(y, dtype=np.float64),
                        np.ascontiguousarray(fold_ids, dtype=np.int32),
                        int(n_bins),
                        [float(value) for value in alphas],
                    )
                )
                rows = (
                    np.arange(len(codes), dtype=np.int64)
                    if output_rows is None
                    else np.asarray(output_rows, dtype=np.int64)
                )
                native["oof"] = np.asarray(native["oof"], dtype=np.float64)[rows]
                native["full_encoding"] = np.asarray(
                    native["full_encoding"], dtype=np.float64
                )
                native["unknown_encoding"] = np.asarray(
                    native["unknown_encoding"], dtype=np.float64
                )
                native["native"] = True
                return native
            except Exception:
                pass

        n_folds = int(fold_ids.max() + 1)
        flat = fold_ids.astype(np.int64) * n_bins + codes
        fold_count = np.bincount(
            flat,
            minlength=n_folds * n_bins,
        ).reshape(n_folds, n_bins)
        fold_sum = np.bincount(
            flat,
            weights=y,
            minlength=n_folds * n_bins,
        ).reshape(n_folds, n_bins)
        fold_sumsq = np.bincount(
            flat,
            weights=np.asarray(y, dtype=np.float64) ** 2,
            minlength=n_folds * n_bins,
        ).reshape(n_folds, n_bins)
        full_count = fold_count.sum(axis=0)
        full_sum = fold_sum.sum(axis=0)
        global_mean = float(np.mean(y))
        n_rows = max(int(len(y)), 1)
        best: dict[str, Any] | None = None

        for alpha in alphas:
            train_count = full_count[None, :] - fold_count
            train_sum = full_sum[None, :] - fold_sum
            fold_train_count = train_count.sum(axis=1)
            fold_train_sum = train_sum.sum(axis=1)
            priors = fold_train_sum / np.maximum(fold_train_count, 1)
            maps = (train_sum + alpha * priors[:, None]) / (
                train_count + alpha
            )

            sse = np.sum(
                fold_sumsq
                - 2.0 * maps * fold_sum
                + (maps * maps) * fold_count
            )
            mse = float(sse / n_rows)

            heldout_count = fold_count.sum(axis=1)
            heldout_sum = fold_sum.sum(axis=1)
            heldout_sumsq = fold_sumsq.sum(axis=1)
            baseline_sse = np.sum(
                heldout_sumsq
                - 2.0 * priors * heldout_sum
                + (priors * priors) * heldout_count
            )
            baseline_mse = float(baseline_sse / n_rows)
            relative_loss = mse / max(baseline_mse, _EPS)
            full_map = (full_sum + alpha * global_mean) / (
                full_count + alpha
            )
            candidate = {
                "alpha": alpha,
                "maps": maps,
                "full_encoding": full_map,
                "unknown_encoding": np.asarray([global_mean]),
                "loss": mse,
                "selection_loss": relative_loss,
                "raw_loss": mse,
                "baseline_loss": baseline_mse,
                "quality": max(0.0, 1.0 - relative_loss),
            }
            if (
                best is None
                or candidate["selection_loss"] < best["selection_loss"]
            ):
                best = candidate

        assert best is not None
        best["oof"] = self._materialize_rows(
            np.asarray(best.pop("maps")),
            fold_ids,
            codes,
            output_rows,
        )
        return best

    def _fit_multiclass_codes(
        self,
        codes: np.ndarray,
        n_bins: int,
        y: np.ndarray,
        fold_ids: np.ndarray,
        n_classes: int,
        alphas: list[float],
        *,
        output_rows: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if _native is not None and hasattr(_native, "supervised_multiclass_codes"):
            try:
                native = dict(
                    _native.supervised_multiclass_codes(
                        np.ascontiguousarray(codes, dtype=np.int32),
                        np.ascontiguousarray(y, dtype=np.int32),
                        np.ascontiguousarray(fold_ids, dtype=np.int32),
                        int(n_bins),
                        int(n_classes),
                        [float(value) for value in alphas],
                        float(self.woe_clip),
                    )
                )
                full = np.asarray(native["full_encoding"], dtype=np.float64)
                native["full_encoding"] = full.reshape(n_bins, n_classes)
                oof = np.asarray(native["oof"], dtype=np.float64).reshape(
                    len(codes), n_classes
                )
                if output_rows is not None:
                    oof = oof[np.asarray(output_rows, dtype=np.int64)]
                native["oof"] = oof
                native["unknown_encoding"] = np.asarray(
                    native["unknown_encoding"], dtype=np.float64
                )
                native["native"] = True
                return native
            except Exception:
                pass

        n_folds = int(fold_ids.max() + 1)
        flat = (
            (fold_ids.astype(np.int64) * n_bins + codes) * n_classes + y
        )
        fold_counts = np.bincount(
            flat,
            minlength=n_folds * n_bins * n_classes,
        ).reshape(n_folds, n_bins, n_classes)
        full_counts = fold_counts.sum(axis=0)
        full_class = full_counts.sum(axis=0)
        full_total = float(full_class.sum())
        heldout_class = fold_counts.sum(axis=1)
        n_rows = max(int(len(y)), 1)
        best: dict[str, Any] | None = None

        for alpha in alphas:
            train_counts = full_counts[None, :, :] - fold_counts
            train_class = train_counts.sum(axis=1)
            train_total = train_class.sum(axis=1)
            train_rest = (
                train_counts.sum(axis=2, keepdims=True) - train_counts
            )
            class_rest = train_total[:, None] - train_class
            event_dist = (train_counts + alpha) / (
                train_class[:, None, :] + alpha * n_bins
            )
            rest_dist = (train_rest + alpha) / (
                class_rest[:, None, :] + alpha * n_bins
            )
            maps = np.clip(
                np.log(event_dist / rest_dist),
                -self.woe_clip,
                self.woe_clip,
            )
            maps = np.where(
                train_counts.sum(axis=2, keepdims=True) > 0,
                maps,
                0.0,
            )
            priors = (train_class + alpha) / (
                train_total[:, None] + alpha * n_classes
            )
            prior_clip = np.clip(priors, _EPS, 1.0)
            baseline_loss = -float(
                np.sum(heldout_class * np.log(prior_clip)) / n_rows
            )

            logits = np.log(prior_clip)[:, None, :] + maps
            logits -= logits.max(axis=2, keepdims=True)
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum(axis=2, keepdims=True)
            probabilities = np.clip(probabilities, _EPS, 1.0)
            loss = -float(
                np.sum(fold_counts * np.log(probabilities)) / n_rows
            )

            full_rest = (
                full_counts.sum(axis=1, keepdims=True) - full_counts
            )
            full_class_rest = full_total - full_class
            event_full_dist = (full_counts + alpha) / (
                full_class[None, :] + alpha * n_bins
            )
            rest_full_dist = (full_rest + alpha) / (
                full_class_rest[None, :] + alpha * n_bins
            )
            full_map = np.clip(
                np.log(event_full_dist / rest_full_dist),
                -self.woe_clip,
                self.woe_clip,
            )
            full_map = np.where(
                full_counts.sum(axis=1, keepdims=True) > 0,
                full_map,
                0.0,
            )

            joint = full_counts / max(full_total, 1.0)
            p_bin = joint.sum(axis=1, keepdims=True)
            p_class = joint.sum(axis=0, keepdims=True)
            expected = p_bin @ p_class
            valid = joint > 0
            mutual_information = float(
                np.sum(
                    joint[valid]
                    * np.log(
                        joint[valid] / np.maximum(expected[valid], _EPS)
                    )
                )
            )
            quality = max(
                0.0,
                1.0 - loss / max(baseline_loss, _EPS),
            )
            candidate = {
                "alpha": alpha,
                "maps": maps,
                "full_encoding": full_map,
                "unknown_encoding": np.zeros(
                    n_classes,
                    dtype=np.float64,
                ),
                "loss": loss,
                "baseline_loss": baseline_loss,
                "quality": quality,
                "mutual_information": max(mutual_information, 0.0),
            }
            if best is None or candidate["loss"] < best["loss"]:
                best = candidate

        assert best is not None
        best["oof"] = self._materialize_rows(
            np.asarray(best.pop("maps")),
            fold_ids,
            codes,
            output_rows,
        )
        return best
