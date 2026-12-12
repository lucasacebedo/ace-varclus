"""Fast supervised optimal binning over bounded quantile prebins."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
