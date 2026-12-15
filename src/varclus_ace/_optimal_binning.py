"""Fast supervised optimal binning over bounded quantile prebins."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from . import _native
except ImportError:
    _native = None


@dataclass(frozen=True)
class BinningCandidate:
    codes: np.ndarray
    edges: np.ndarray
    n_bins: int
    missing_bin_index: int | None
    prebins: int
    merge_steps: int


def _remap_codes(base_codes, groups, base_missing):
    mapping = np.empty(max(end for _, end in groups) + 1, dtype=np.int32)
    for new_code, (start, end) in enumerate(groups):
        mapping[start : end + 1] = new_code
    output = np.empty_like(base_codes, dtype=np.int32)
    finite = base_codes >= 0
    if base_missing is not None:
        finite &= base_codes != base_missing
    output[finite] = mapping[base_codes[finite]]
    missing = None
    if base_missing is not None:
        missing = len(groups)
        output[base_codes == base_missing] = missing
    return output, missing


def _group_edges(base_edges, groups):
    if len(groups) <= 1:
        return np.asarray([], dtype=np.float64)
    return np.asarray(
        [base_edges[groups[index][1]] for index in range(len(groups) - 1)],
        dtype=np.float64,
    )


def _binary_cost(event, total, left, right):
    ls, le = left
    rs, re = right
    lt = float(total[ls : le + 1].sum())
    rt = float(total[rs : re + 1].sum())
    if lt <= 0.0 or rt <= 0.0:
        return 0.0
    lp = float(event[ls : le + 1].sum()) / lt
    rp = float(event[rs : re + 1].sum()) / rt
    support = 2.0 * lt * rt / max(lt + rt, 1.0)
    return abs(lp - rp) * np.sqrt(support)


def _multiclass_cost(class_counts, left, right):
    ls, le = left
    rs, re = right
    lc = class_counts[:, ls : le + 1].sum(axis=1)
    rc = class_counts[:, rs : re + 1].sum(axis=1)
    lt = float(lc.sum())
    rt = float(rc.sum())
    if lt <= 0.0 or rt <= 0.0:
        return 0.0
    support = 2.0 * lt * rt / max(lt + rt, 1.0)
    return float(np.abs(lc / lt - rc / rt).sum()) * np.sqrt(support)


def _regression_cost(sums, counts, left, right):
    ls, le = left
    rs, re = right
    ln = float(counts[ls : le + 1].sum())
    rn = float(counts[rs : re + 1].sum())
    if ln <= 0.0 or rn <= 0.0:
        return 0.0
    lm = float(sums[ls : le + 1].sum()) / ln
    rm = float(sums[rs : re + 1].sum()) / rn
    support = 2.0 * ln * rn / max(ln + rn, 1.0)
    return abs(lm - rm) * np.sqrt(support)


def optimal_merge_path(
    base_codes,
    base_edges,
    base_n_bins,
    missing_bin_index,
    y,
    target_type,
    candidate_bin_counts,
):
    """Return candidate partitions along a supervised adjacent-merge path.

    The row-level scan is done once by the quantile prebinning step. Merges
    use only per-prebin sufficient statistics and therefore stay tiny.
    """
    finite_bins = int(base_n_bins - int(missing_bin_index is not None))
    if finite_bins <= 1:
        return [
            BinningCandidate(
                np.asarray(base_codes, dtype=np.int32),
                np.asarray(base_edges, dtype=np.float64),
                int(base_n_bins),
                missing_bin_index,
                finite_bins,
                0,
            )
        ]

    finite_mask = np.ones(len(base_codes), dtype=bool)
    if missing_bin_index is not None:
        finite_mask &= base_codes != int(missing_bin_index)
    finite_codes = np.asarray(base_codes[finite_mask], dtype=np.int32)
    target = np.asarray(y)[finite_mask]
    counts = np.bincount(finite_codes, minlength=finite_bins).astype(np.float64)

    if target_type == "binary":
        event = np.bincount(
            finite_codes,
            weights=target.astype(np.float64),
            minlength=finite_bins,
        )
        def cost(left, right):
            return _binary_cost(event, counts, left, right)
    elif target_type == "multiclass":
        n_classes = int(np.max(target)) + 1
        class_counts = np.vstack([
            np.bincount(
                finite_codes,
                weights=(target == class_index).astype(np.float64),
                minlength=finite_bins,
            )
            for class_index in range(n_classes)
        ])
        def cost(left, right):
            return _multiclass_cost(class_counts, left, right)
    else:
        sums = np.bincount(
            finite_codes,
            weights=target.astype(np.float64),
            minlength=finite_bins,
        )
        def cost(left, right):
            return _regression_cost(sums, counts, left, right)

    wanted = sorted(
        {max(1, min(int(value), finite_bins)) for value in candidate_bin_counts},
        reverse=True,
    )
    groups = [(index, index) for index in range(finite_bins)]
    output = []

    def snapshot():
        codes, missing = _remap_codes(
            np.asarray(base_codes, dtype=np.int32),
            groups,
            missing_bin_index,
        )
        edges = _group_edges(np.asarray(base_edges, dtype=np.float64), groups)
        output.append(
            BinningCandidate(
                codes,
                edges,
                len(groups) + int(missing is not None),
                missing,
                finite_bins,
                finite_bins - len(groups),
            )
        )

    if len(groups) in wanted:
        snapshot()
    minimum = min(wanted)
    while len(groups) > minimum:
        costs = [cost(groups[i], groups[i + 1]) for i in range(len(groups) - 1)]
        merge_at = int(np.argmin(np.asarray(costs, dtype=np.float64)))
        groups[merge_at : merge_at + 2] = [
            (groups[merge_at][0], groups[merge_at + 1][1])
        ]
        if len(groups) in wanted:
            snapshot()

    output.sort(key=lambda candidate: candidate.n_bins)
    return output

def _quantile_prebins(values, target_bins, has_missing):
    values = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(values)
    finite = values[finite_mask]
    if finite.size == 0:
        codes = np.full(len(values), -1, dtype=np.int32)
        missing_index = 0 if has_missing else None
        if has_missing:
            codes[:] = 0
        return codes, np.asarray([], dtype=np.float64), int(has_missing), missing_index

    if float(np.min(finite)) == float(np.max(finite)):
        edges = np.asarray([], dtype=np.float64)
    else:
        probabilities = np.linspace(
            0.0,
            1.0,
            max(2, int(target_bins)) + 1,
            dtype=np.float64,
        )[1:-1]
        edges = np.unique(
            np.quantile(
                finite,
                probabilities,
                method="linear",
            )
        ).astype(np.float64, copy=False)

    codes = np.searchsorted(edges, values, side="right").astype(np.int32)
    finite_bins = len(edges) + 1
    missing_index = finite_bins if has_missing else None
    missing = ~finite_mask
    if missing.any():
        if missing_index is None:
            codes[missing] = -1
        else:
            codes[missing] = missing_index
    return (
        codes,
        edges,
        finite_bins + int(missing_index is not None),
        missing_index,
    )


def _assign_edges(values, edges, has_missing):
    values = np.asarray(values, dtype=np.float64)
    codes = np.searchsorted(edges, values, side="right").astype(np.int32)
    missing_index = len(edges) + 1 if has_missing else None
    missing = ~np.isfinite(values)
    if missing.any():
        if missing_index is None:
            codes[missing] = -1
        else:
            codes[missing] = missing_index
    return codes, missing_index


def _logit(value):
    value = np.clip(value, np.finfo(np.float64).eps, 1.0 - np.finfo(np.float64).eps)
    return np.log(value / (1.0 - value))


def fit_binary_optimal_woe(
    values,
    y,
    fold_ids,
    candidate_bin_counts,
    alphas,
    woe_clip,
    bin_penalty,
    prebin_count,
    has_missing,
    min_bin_fraction=0.01,
    min_events=5,
    min_nonevents=5,
    mode="woe",
    output_rows=None,
    _allow_null_model=False,
):
    """Fit leakage-resistant supervised cuts and WOE/target maps.

    Base quantile prebins are target-free. Every validation fold gets cuts
    learned only from the complementary training folds. Candidate complexity
    is selected by OOF log-loss plus a small final-bin penalty.
    """
    values = np.asarray(values, dtype=np.float64)
    y = np.asarray(y, dtype=np.int8)
    fold_ids = np.asarray(fold_ids, dtype=np.int32)
    n_rows = max(len(y), 1)
    n_folds = int(fold_ids.max() + 1)
    # Search informative partitions first. The one-bin model is only used
    # after a relaxed k>=2 search also fails; otherwise a stable null model can
    # suppress deterministic signals whose pure edge bins violate guardrails.
    if _allow_null_model:
        candidate_bin_counts = [1]
    else:
        candidate_bin_counts = sorted(
            {int(v) for v in candidate_bin_counts if int(v) >= 2}
        )
    min_bin_fraction = float(min_bin_fraction)
    min_events = int(min_events)
    min_nonevents = int(min_nonevents)

    fold_candidates = {bins: [] for bins in candidate_bin_counts}
    fold_prebins: list[int] = []
    for fold in range(n_folds):
        train_mask = fold_ids != fold
        valid_mask = ~train_mask
        (
            fold_base_codes,
            fold_base_edges,
            fold_base_n_bins,
            fold_missing_bin,
        ) = _quantile_prebins(
            values[train_mask],
            prebin_count,
            has_missing,
        )
        fold_prebins.append(
            int(fold_base_n_bins - int(fold_missing_bin is not None))
        )
        path = optimal_merge_path(
            fold_base_codes,
            fold_base_edges,
            fold_base_n_bins,
            fold_missing_bin,
            y[train_mask],
            "binary",
            candidate_bin_counts,
        )
        by_finite_bins = {
            int(candidate.n_bins - int(candidate.missing_bin_index is not None)): candidate
            for candidate in path
        }
        for requested in candidate_bin_counts:
            if requested not in by_finite_bins:
                continue
            candidate = by_finite_bins[requested]
            train_codes, train_missing = _assign_edges(
                values[train_mask], candidate.edges, has_missing
            )
            valid_codes, _ = _assign_edges(
                values[valid_mask], candidate.edges, has_missing
            )
            n_bins = len(candidate.edges) + 1 + int(train_missing is not None)
            train_event = np.bincount(
                train_codes, weights=y[train_mask], minlength=n_bins
            ).astype(np.float64)
            train_total = np.bincount(train_codes, minlength=n_bins).astype(np.float64)
            train_nonevent = train_total - train_event
            valid_event = np.bincount(
                valid_codes, weights=y[valid_mask], minlength=n_bins
            ).astype(np.float64)
            valid_total = np.bincount(valid_codes, minlength=n_bins).astype(np.float64)
            valid_nonevent = valid_total - valid_event
            finite_n_bins = int(n_bins - int(train_missing is not None))
            finite_total = train_total[:finite_n_bins]
            finite_event = train_event[:finite_n_bins]
            finite_nonevent = train_nonevent[:finite_n_bins]
            minimum_count = max(1.0, min_bin_fraction * float(train_mask.sum()))
            if (
                np.any(finite_total < minimum_count)
                or np.any(finite_event < min_events)
                or np.any(finite_nonevent < min_nonevents)
            ):
                continue
            fold_candidates[requested].append(
                {
                    "fold": fold,
                    "valid_mask": valid_mask,
                    "valid_codes": valid_codes,
                    "edges": candidate.edges,
                    "train_event": train_event,
                    "train_nonevent": train_nonevent,
                    "train_total": train_total,
                    "valid_event": valid_event,
                    "valid_nonevent": valid_nonevent,
                    "n_bins": n_bins,
                }
            )

    best = None
    eps = np.finfo(np.float64).eps
    for requested in candidate_bin_counts:
        parts = fold_candidates.get(requested, [])
        if len(parts) != n_folds:
            continue
        for alpha in alphas:
            total_loss = 0.0
            total_baseline = 0.0
            for part in parts:
                train_event = part["train_event"]
                train_nonevent = part["train_nonevent"]
                train_total = part["train_total"]
                total_event = float(train_event.sum())
                total_nonevent = float(train_nonevent.sum())
                total_train = total_event + total_nonevent
                prior = (total_event + alpha) / (total_train + 2.0 * alpha)
                prior_clip = float(np.clip(prior, eps, 1.0 - eps))
                if mode == "target":
                    mapping = (train_event + alpha * prior) / (train_total + alpha)
                    probability = np.clip(mapping, eps, 1.0 - eps)
                else:
                    event_dist = (train_event + alpha) / (
                        total_event + alpha * part["n_bins"]
                    )
                    nonevent_dist = (train_nonevent + alpha) / (
                        total_nonevent + alpha * part["n_bins"]
                    )
                    mapping = np.clip(
                        np.log(event_dist / nonevent_dist), -woe_clip, woe_clip
                    )
                    mapping = np.where(train_total > 0, mapping, 0.0)
                    probability = 1.0 / (
                        1.0 + np.exp(-np.clip(_logit(prior_clip) + mapping, -35.0, 35.0))
                    )
                probability = np.clip(probability, eps, 1.0 - eps)
                total_loss += -float(
                    np.sum(
                        part["valid_event"] * np.log(probability)
                        + part["valid_nonevent"] * np.log(1.0 - probability)
                    )
                )
                total_baseline += -float(
                    np.sum(
                        part["valid_event"] * np.log(prior_clip)
                        + part["valid_nonevent"] * np.log(1.0 - prior_clip)
                    )
                )
            loss = total_loss / n_rows
            baseline_loss = total_baseline / n_rows
            selection_loss = loss + float(bin_penalty) * requested
            quality = max(0.0, 1.0 - loss / max(baseline_loss, eps))
            candidate_score = {
                "finite_bins": requested,
                "alpha": float(alpha),
                "loss": float(loss),
                "baseline_loss": float(baseline_loss),
                "selection_loss": float(selection_loss),
                "quality": float(quality),
            }
            if best is None or candidate_score["selection_loss"] < best["selection_loss"]:
                best = candidate_score

    if best is None:
        if (
            not _allow_null_model
            and (min_bin_fraction > 0.0 or min_events > 0 or min_nonevents > 0)
        ):
            relaxed = fit_binary_optimal_woe(
                values,
                y,
                fold_ids,
                candidate_bin_counts,
                alphas,
                woe_clip,
                bin_penalty,
                prebin_count,
                has_missing,
                min_bin_fraction=0.0,
                min_events=0,
                min_nonevents=0,
                mode=mode,
                output_rows=output_rows,
                _allow_null_model=False,
            )
            relaxed["guardrails_relaxed"] = True
            return relaxed
        if not _allow_null_model:
            null_model = fit_binary_optimal_woe(
                values,
                y,
                fold_ids,
                [1],
                alphas,
                woe_clip,
                bin_penalty,
                prebin_count,
                has_missing,
                min_bin_fraction=0.0,
                min_events=0,
                min_nonevents=0,
                mode=mode,
                output_rows=output_rows,
                _allow_null_model=True,
            )
            null_model["guardrails_relaxed"] = True
            return null_model
        raise RuntimeError("Optimal binning could not build even the one-bin OOF fallback.")

    chosen_bins = int(best["finite_bins"])
    chosen_alpha = float(best["alpha"])
    oof = np.zeros(len(y), dtype=np.float64)
    for part in fold_candidates[chosen_bins]:
        train_event = part["train_event"]
        train_nonevent = part["train_nonevent"]
        train_total = part["train_total"]
        total_event = float(train_event.sum())
        total_nonevent = float(train_nonevent.sum())
        prior = (total_event + chosen_alpha) / (
            total_event + total_nonevent + 2.0 * chosen_alpha
        )
        if mode == "target":
            mapping = (train_event + chosen_alpha * prior) / (train_total + chosen_alpha)
        else:
            event_dist = (train_event + chosen_alpha) / (
                total_event + chosen_alpha * part["n_bins"]
            )
            nonevent_dist = (train_nonevent + chosen_alpha) / (
                total_nonevent + chosen_alpha * part["n_bins"]
            )
            mapping = np.clip(
                np.log(event_dist / nonevent_dist), -woe_clip, woe_clip
            )
            mapping = np.where(train_total > 0, mapping, 0.0)
        rows = np.flatnonzero(part["valid_mask"])
        oof[rows] = mapping[part["valid_codes"]]

    (
        final_base_codes,
        final_base_edges,
        final_base_n_bins,
        final_missing_base,
    ) = _quantile_prebins(
        values,
        prebin_count,
        has_missing,
    )
    final_prebins = int(
        final_base_n_bins - int(final_missing_base is not None)
    )
    chosen_bins = min(chosen_bins, final_prebins)
    final_path = optimal_merge_path(
        final_base_codes,
        final_base_edges,
        final_base_n_bins,
        final_missing_base,
        y,
        "binary",
        [chosen_bins],
    )
    final = final_path[0]
    final_codes, final_missing = _assign_edges(values, final.edges, has_missing)
    final_n_bins = len(final.edges) + 1 + int(final_missing is not None)
    full_event = np.bincount(final_codes, weights=y, minlength=final_n_bins).astype(np.float64)
    full_total = np.bincount(final_codes, minlength=final_n_bins).astype(np.float64)
    full_nonevent = full_total - full_event
    total_event = float(full_event.sum())
    total_nonevent = float(full_nonevent.sum())
    global_prior = (total_event + chosen_alpha) / (
        total_event + total_nonevent + 2.0 * chosen_alpha
    )
    information_value = 0.0
    if mode == "target":
        full_map = (full_event + chosen_alpha * global_prior) / (full_total + chosen_alpha)
        unknown = np.asarray([global_prior], dtype=np.float64)
    else:
        event_dist = (full_event + chosen_alpha) / (
            total_event + chosen_alpha * final_n_bins
        )
        nonevent_dist = (full_nonevent + chosen_alpha) / (
            total_nonevent + chosen_alpha * final_n_bins
        )
        full_map = np.clip(
            np.log(event_dist / nonevent_dist), -woe_clip, woe_clip
        )
        full_map = np.where(full_total > 0, full_map, 0.0)
        information_value = max(
            float(np.sum((event_dist - nonevent_dist) * full_map)), 0.0
        )
        unknown = np.asarray([0.0], dtype=np.float64)

    rows = (
        np.arange(len(y), dtype=np.int64)
        if output_rows is None
        else np.asarray(output_rows, dtype=np.int64)
    )
    return {
        "edges": np.asarray(final.edges, dtype=np.float64),
        "missing_bin_index": final_missing,
        "n_bins": int(final_n_bins),
        "alpha": chosen_alpha,
        "full_encoding": np.asarray(full_map, dtype=np.float64),
        "unknown_encoding": unknown,
        "oof": oof[rows],
        "loss": float(best["loss"]),
        "baseline_loss": float(best["baseline_loss"]),
        "selection_loss": float(best["selection_loss"]),
        "quality": float(best["quality"]),
        "information_value": float(information_value),
        "prebins": int(final_prebins),
        "merge_steps": int(final_prebins - chosen_bins),
        "fold_prebins_min": int(min(fold_prebins)) if fold_prebins else 0,
        "fold_prebins_max": int(max(fold_prebins)) if fold_prebins else 0,
        "candidate_bins": tuple(candidate_bin_counts),
        "min_bin_fraction": float(min_bin_fraction),
        "min_events": int(min_events),
        "min_nonevents": int(min_nonevents),
        "guardrails_relaxed": False,
    }


# Keep the NumPy/Python implementation as a correctness and source-only
# fallback. Wheels use the fully native engine by default.
_fit_binary_optimal_woe_python = fit_binary_optimal_woe


def native_optimal_available() -> bool:
    return _native is not None and hasattr(_native, "optimal_binary_woe")


def fit_binary_optimal_woe(
    values,
    y,
    fold_ids,
    candidate_bin_counts,
    alphas,
    woe_clip,
    bin_penalty,
    prebin_count,
    has_missing,
    min_bin_fraction=0.01,
    min_events=5,
    min_nonevents=5,
    mode="woe",
    output_rows=None,
):
    """Run binary OOF optimal binning in Rust, with the Python reference fallback."""
    native_error = None
    if native_optimal_available():
        try:
            values_array = np.ascontiguousarray(values, dtype=np.float64)
            y_array = np.ascontiguousarray(y, dtype=np.int8)
            fold_array = np.ascontiguousarray(fold_ids, dtype=np.int32)
            rows_array = (
                None
                if output_rows is None
                else np.ascontiguousarray(output_rows, dtype=np.int64)
            )
            result = dict(
                _native.optimal_binary_woe(
                    values_array,
                    y_array,
                    fold_array,
                    [int(value) for value in candidate_bin_counts],
                    [float(value) for value in alphas],
                    float(woe_clip),
                    float(bin_penalty),
                    int(prebin_count),
                    bool(has_missing),
                    float(min_bin_fraction),
                    int(min_events),
                    int(min_nonevents),
                    mode == "target",
                    rows_array,
                )
            )
            missing = int(result["missing_bin_index"])
            result["missing_bin_index"] = None if missing < 0 else missing
            result["candidate_bins"] = tuple(int(v) for v in result["candidate_bins"])
            result["edges"] = np.asarray(result["edges"], dtype=np.float64)
            result["full_encoding"] = np.asarray(
                result["full_encoding"], dtype=np.float64
            )
            result["unknown_encoding"] = np.asarray(
                result["unknown_encoding"], dtype=np.float64
            )
            result["oof"] = np.asarray(result["oof"], dtype=np.float64)
            result["native_error"] = None
            return result
        except Exception as error:
            # Native acceleration is never allowed to make preprocessing fail,
            # but a fallback must remain observable in diagnostics.
            native_error = f"{type(error).__name__}: {error}"

    result = _fit_binary_optimal_woe_python(
        values,
        y,
        fold_ids,
        candidate_bin_counts,
        alphas,
        woe_clip,
        bin_penalty,
        prebin_count,
        has_missing,
        min_bin_fraction=min_bin_fraction,
        min_events=min_events,
        min_nonevents=min_nonevents,
        mode=mode,
        output_rows=output_rows,
    )
    result.setdefault("trend", "none")
    result["engine"] = (
        "python_reference_fallback"
        if native_error is not None
        else "python_reference"
    )
    result["native_error"] = native_error
    return result
