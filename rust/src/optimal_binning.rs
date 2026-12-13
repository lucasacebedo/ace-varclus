//! Native leakage-resistant optimal binning for binary targets.
//!
//! Design goals:
//! - sort each feature once;
//! - derive fold-specific target-free quantile prebins from that order;
//! - optimize *information value* (not WoE mislabeled as IV);
//! - enforce monotonic event-rate partitions when feasible;
//! - evaluate model complexity and smoothing by true out-of-fold log-loss;
//! - relax stability guardrails rather than fail on rare-event data.

#![allow(clippy::needless_range_loop)]

use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Trend {
    Increasing,
    Decreasing,
}

impl Trend {
    fn as_str(self) -> &'static str {
        match self {
            Self::Increasing => "increasing",
            Self::Decreasing => "decreasing",
        }
    }

    fn accepts(self, previous: f64, current: f64) -> bool {
        let tolerance = 1e-12;
        match self {
            Self::Increasing => current + tolerance >= previous,
            Self::Decreasing => current <= previous + tolerance,
        }
    }
}

#[derive(Clone, Debug)]
struct Segment {
    event: f64,
    nonevent: f64,
    rate: f64,
    iv: f64,
}

#[derive(Clone, Debug)]
struct Node {
    score: f64,
    previous_start: Option<usize>,
}

#[derive(Clone, Debug)]
struct Partition {
    segments: Vec<(usize, usize)>,
    score: f64,
    trend: Trend,
}

#[derive(Clone, Debug)]
struct FoldCandidate {
    edges: Vec<f64>,
    train_event: Vec<f64>,
    train_nonevent: Vec<f64>,
    valid_event: Vec<f64>,
    valid_nonevent: Vec<f64>,
    finite_bins: usize,
    prebins: usize,
    relaxed: bool,
}

#[derive(Clone, Debug)]
struct FoldResult {
    fold: i32,
    candidates: Vec<FoldCandidate>,
}

#[derive(Clone, Debug)]
pub struct OptimalBinningResult {
    pub edges: Vec<f64>,
    pub missing_bin: isize,
    pub n_bins: usize,
    pub alpha: f64,
    pub full_encoding: Vec<f64>,
    pub unknown_encoding: f64,
    pub oof: Vec<f64>,
    pub loss: f64,
    pub baseline_loss: f64,
    pub selection_loss: f64,
    pub quality: f64,
    pub information_value: f64,
    pub prebins: usize,
    pub merge_steps: usize,
    pub fold_prebins_min: usize,
    pub fold_prebins_max: usize,
    pub candidate_bins: Vec<usize>,
    pub min_bin_fraction: f64,
    pub min_events: usize,
    pub min_nonevents: usize,
    pub guardrails_relaxed: bool,
    pub screened: bool,
    pub monotonic: bool,
    pub trend: String,
}

#[derive(Clone, Copy, Debug)]
pub struct OptimalBinningConfig<'a> {
    pub candidate_bins: &'a [usize],
    pub alphas: &'a [f64],
    pub woe_clip: f64,
    pub bin_penalty: f64,
    pub prebin_count: usize,
    pub min_bin_fraction: f64,
    pub min_events: usize,
    pub min_nonevents: usize,
    pub screening_threshold: f64,
    pub mode_target: bool,
}

fn quantile_edges(sorted: &[f64], requested: usize) -> Vec<f64> {
    if sorted.len() < 2 || requested <= 1 || sorted[0] == sorted[sorted.len() - 1] {
        return Vec::new();
    }

    // Rank boundaries rather than interpolated quantiles. Every cut lies
    // strictly between two observed distinct values, so sparse/discrete
    // variables cannot manufacture empty prebins between observed levels.
    let mut edges = Vec::with_capacity(requested.saturating_sub(1));
    for bin in 1..requested {
        let position = (bin * sorted.len()) / requested;
        if position == 0 || position >= sorted.len() {
            continue;
        }
        let left = sorted[position - 1];
        let right = sorted[position];
        if left < right {
            let midpoint = left + (right - left) * 0.5;
            if midpoint.is_finite() {
                edges.push(midpoint);
            } else {
                edges.push(left);
            }
        }
    }
    edges.sort_by(f64::total_cmp);
    edges.dedup_by(|left, right| *left == *right);
    edges
}

#[inline]
fn bin_right(edges: &[f64], value: f64) -> usize {
    edges.partition_point(|edge| *edge <= value)
}

fn segment_stats(
    prefix_event: &[f64],
    prefix_nonevent: &[f64],
    start: usize,
    end: usize,
    total_event: f64,
    total_nonevent: f64,
) -> Segment {
    let before_event = if start == 0 { 0.0 } else { prefix_event[start - 1] };
    let before_nonevent = if start == 0 { 0.0 } else { prefix_nonevent[start - 1] };
    let event = prefix_event[end] - before_event;
    let nonevent = prefix_nonevent[end] - before_nonevent;
    let total = event + nonevent;
    let rate = if total > 0.0 { event / total } else { 0.0 };

    // Standard additive IV. A Haldane 0.5 correction is used only when a
    // segment has zero events or zero non-events. Class denominators are
    // fixed, so the segment score is independent of the requested final k and
    // one dynamic-programming pass can recover every requested complexity.
    let corrected_event = if event > 0.0 { event } else { 0.5 };
    let corrected_nonevent = if nonevent > 0.0 { nonevent } else { 0.5 };
    let event_share = corrected_event / total_event.max(f64::EPSILON);
    let nonevent_share = corrected_nonevent / total_nonevent.max(f64::EPSILON);
    let woe = (event_share / nonevent_share.max(f64::EPSILON)).ln();
    let iv = (event_share - nonevent_share) * woe;

    Segment {
        event,
        nonevent,
        rate,
        iv: iv.max(0.0),
    }
}

fn prefix(values: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(values.len());
    let mut running = 0.0;
    for &value in values {
        running += value;
        out.push(running);
    }
    out
}

fn valid_segment(
    segment: &Segment,
    minimum_count: f64,
    min_events: usize,
    min_nonevents: usize,
) -> bool {
    segment.event + segment.nonevent >= minimum_count
        && segment.event >= min_events as f64
        && segment.nonevent >= min_nonevents as f64
}

fn reconstruct_partition(
    dp: &[Vec<Vec<Option<Node>>>],
    bins: usize,
    m: usize,
    trend: Trend,
) -> Option<Partition> {
    if bins == 0 || bins >= dp.len() || m == 0 {
        return None;
    }
    let final_end = m - 1;
    let mut best_start = None;
    let mut best_score = f64::NEG_INFINITY;
    for start in 0..m {
        if let Some(node) = dp[bins][final_end][start].as_ref() {
            if node.score > best_score {
                best_score = node.score;
                best_start = Some(start);
            }
        }
    }

    let mut start = best_start?;
    let mut end = final_end;
    let mut k = bins;
    let mut reconstructed = Vec::with_capacity(bins);
    loop {
        reconstructed.push((start, end));
        if k == 1 {
            break;
        }
        let node = dp[k][end][start].as_ref()?;
        let previous_start = node.previous_start?;
        end = start - 1;
        start = previous_start;
        k -= 1;
    }
    reconstructed.reverse();

    Some(Partition {
        segments: reconstructed,
        score: best_score,
        trend,
    })
}

fn monotonic_partition_table(
    event: &[f64],
    nonevent: &[f64],
    requested_bins: &[usize],
    trend: Trend,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
) -> Vec<Option<Partition>> {
    let m = event.len();
    let max_bins = requested_bins
        .iter()
        .copied()
        .filter(|&value| value >= 1)
        .max()
        .unwrap_or(0)
        .min(m);
    let mut output = vec![None; max_bins + 1];
    if m == 0 || max_bins == 0 {
        return output;
    }

    let total_event: f64 = event.iter().sum();
    let total_nonevent: f64 = nonevent.iter().sum();
    if total_event <= 0.0 || total_nonevent <= 0.0 {
        return output;
    }
    let total = total_event + total_nonevent;
    let minimum_count = (min_bin_fraction * total).max(1.0);
    let event_prefix = prefix(event);
    let nonevent_prefix = prefix(nonevent);

    let mut segments = vec![vec![None::<Segment>; m]; m];
    for start in 0..m {
        for end in start..m {
            let segment = segment_stats(
                &event_prefix,
                &nonevent_prefix,
                start,
                end,
                total_event,
                total_nonevent,
            );
            if valid_segment(&segment, minimum_count, min_events, min_nonevents) {
                segments[start][end] = Some(segment);
            }
        }
    }

    // dp[k][end][start] means a k-bin partition covering 0..=end where the
    // final bin is start..=end. All k share the same segment IV matrix.
    let mut dp = vec![vec![vec![None::<Node>; m]; m]; max_bins + 1];
    for end in 0..m {
        if let Some(segment) = segments[0][end].as_ref() {
            dp[1][end][0] = Some(Node {
                score: segment.iv,
                previous_start: None,
            });
        }
    }

    for k in 2..=max_bins {
        for end in (k - 1)..m {
            for start in (k - 1)..=end {
                let current = match segments[start][end].as_ref() {
                    Some(value) => value,
                    None => continue,
                };
                let previous_end = start - 1;
                let mut best: Option<Node> = None;
                for previous_start in 0..=previous_end {
                    let previous_node = match dp[k - 1][previous_end][previous_start].as_ref() {
                        Some(value) => value,
                        None => continue,
                    };
                    let previous_segment = match segments[previous_start][previous_end].as_ref() {
                        Some(value) => value,
                        None => continue,
                    };
                    if !trend.accepts(previous_segment.rate, current.rate) {
                        continue;
                    }
                    let score = previous_node.score + current.iv;
                    if best.as_ref().is_none_or(|node| score > node.score) {
                        best = Some(Node {
                            score,
                            previous_start: Some(previous_start),
                        });
                    }
                }
                dp[k][end][start] = best;
            }
        }
    }

    for &bins in requested_bins {
        if bins <= max_bins {
            output[bins] = reconstruct_partition(&dp, bins, m, trend);
        }
    }
    output
}

fn best_monotonic_partitions(
    event: &[f64],
    nonevent: &[f64],
    requested_bins: &[usize],
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
) -> Vec<Option<Partition>> {
    let increasing = monotonic_partition_table(
        event,
        nonevent,
        requested_bins,
        Trend::Increasing,
        min_bin_fraction,
        min_events,
        min_nonevents,
    );
    let decreasing = monotonic_partition_table(
        event,
        nonevent,
        requested_bins,
        Trend::Decreasing,
        min_bin_fraction,
        min_events,
        min_nonevents,
    );
    let size = increasing.len().max(decreasing.len());
    let mut output = vec![None; size];
    for index in 0..size {
        let left = increasing.get(index).and_then(|value| value.clone());
        let right = decreasing.get(index).and_then(|value| value.clone());
        output[index] = match (left, right) {
            (Some(left), Some(right)) => {
                if left.score >= right.score { Some(left) } else { Some(right) }
            }
            (Some(value), None) | (None, Some(value)) => Some(value),
            (None, None) => None,
        };
    }
    output
}

fn best_monotonic_partition(
    event: &[f64],
    nonevent: &[f64],
    bins: usize,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
) -> Option<Partition> {
    best_monotonic_partitions(
        event,
        nonevent,
        &[bins],
        min_bin_fraction,
        min_events,
        min_nonevents,
    )
    .get(bins)
    .and_then(|value| value.clone())
}

fn collapse_counts(values: &[f64], segments: &[(usize, usize)]) -> Vec<f64> {
    let prefix = prefix(values);
    segments
        .iter()
        .map(|&(start, end)| {
            prefix[end] - if start == 0 { 0.0 } else { prefix[start - 1] }
        })
        .collect()
}

fn cut_edges(prebin_edges: &[f64], segments: &[(usize, usize)]) -> Vec<f64> {
    if segments.len() <= 1 {
        return Vec::new();
    }
    segments[..segments.len() - 1]
        .iter()
        .map(|&(_, end)| prebin_edges[end])
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn fold_result(
    fold: i32,
    values: &[f64],
    y: &[i8],
    fold_ids: &[i32],
    sorted_finite_indices: &[usize],
    candidate_bins: &[usize],
    prebin_count: usize,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
) -> FoldResult {
    let max_candidate = candidate_bins.iter().copied().max().unwrap_or(2);
    let train_sorted: Vec<f64> = sorted_finite_indices
        .iter()
        .filter_map(|&index| {
            if fold_ids[index] != fold {
                Some(values[index])
            } else {
                None
            }
        })
        .collect();
    if train_sorted.len() < 2 {
        return FoldResult { fold, candidates: Vec::new() };
    }

    let prebin_edges = quantile_edges(&train_sorted, prebin_count.max(max_candidate));
    let prebins = prebin_edges.len() + 1;
    let mut train_event = vec![0.0; prebins];
    let mut train_nonevent = vec![0.0; prebins];
    let mut valid_event = vec![0.0; prebins];
    let mut valid_nonevent = vec![0.0; prebins];
    let mut train_missing_event = 0.0;
    let mut train_missing_nonevent = 0.0;
    let mut valid_missing_event = 0.0;
    let mut valid_missing_nonevent = 0.0;

    // One row scan per fold, regardless of how many candidate complexities are tested.
    for index in 0..values.len() {
        let value = values[index];
        let target_event = y[index] != 0;
        if !value.is_finite() {
            if fold_ids[index] == fold {
                if target_event {
                    valid_missing_event += 1.0;
                } else {
                    valid_missing_nonevent += 1.0;
                }
            } else if target_event {
                train_missing_event += 1.0;
            } else {
                train_missing_nonevent += 1.0;
            }
            continue;
        }
        let code = bin_right(&prebin_edges, value);
        if fold_ids[index] == fold {
            if target_event {
                valid_event[code] += 1.0;
            } else {
                valid_nonevent[code] += 1.0;
            }
        } else if target_event {
            train_event[code] += 1.0;
        } else {
            train_nonevent[code] += 1.0;
        }
    }

    let feasible_bins: Vec<usize> = candidate_bins
        .iter()
        .copied()
        .filter(|&requested| requested <= prebins)
        .collect();
    let guarded = best_monotonic_partitions(
        &train_event,
        &train_nonevent,
        &feasible_bins,
        min_bin_fraction,
        min_events,
        min_nonevents,
    );
    let relaxed_table = if min_bin_fraction > 0.0 || min_events > 0 || min_nonevents > 0 {
        Some(best_monotonic_partitions(
            &train_event,
            &train_nonevent,
            &feasible_bins,
            0.0,
            0,
            0,
        ))
    } else {
        None
    };

    let candidates = feasible_bins
        .iter()
        .filter_map(|&requested_bins| {
            let guarded_partition = guarded
                .get(requested_bins)
                .and_then(|value| value.clone());
            let (partition, relaxed) = match guarded_partition {
                Some(partition) => (partition, false),
                None => {
                    let partition = relaxed_table
                        .as_ref()
                        .and_then(|table| table.get(requested_bins))
                        .and_then(|value| value.clone())?;
                    (partition, true)
                }
            };

            let mut collapsed_train_event = collapse_counts(&train_event, &partition.segments);
            let mut collapsed_train_nonevent =
                collapse_counts(&train_nonevent, &partition.segments);
            let mut collapsed_valid_event = collapse_counts(&valid_event, &partition.segments);
            let mut collapsed_valid_nonevent =
                collapse_counts(&valid_nonevent, &partition.segments);
            if train_missing_event
                + train_missing_nonevent
                + valid_missing_event
                + valid_missing_nonevent
                > 0.0
            {
                collapsed_train_event.push(train_missing_event);
                collapsed_train_nonevent.push(train_missing_nonevent);
                collapsed_valid_event.push(valid_missing_event);
                collapsed_valid_nonevent.push(valid_missing_nonevent);
            }

            Some(FoldCandidate {
                edges: cut_edges(&prebin_edges, &partition.segments),
                train_event: collapsed_train_event,
                train_nonevent: collapsed_train_nonevent,
                valid_event: collapsed_valid_event,
                valid_nonevent: collapsed_valid_nonevent,
                finite_bins: requested_bins,
                prebins,
                relaxed,
            })
        })
        .collect();

    FoldResult { fold, candidates }
}

fn candidate_loss(
    candidate: &FoldCandidate,
    alpha: f64,
    woe_clip: f64,
    mode_target: bool,
) -> (f64, f64) {
    let total_event: f64 = candidate.train_event.iter().sum();
    let total_nonevent: f64 = candidate.train_nonevent.iter().sum();
    let total_train = total_event + total_nonevent;
    let prior = ((total_event + alpha) / (total_train + 2.0 * alpha))
        .clamp(f64::EPSILON, 1.0 - f64::EPSILON);
    let mut loss = 0.0;
    let mut baseline = 0.0;
    let n_bins = candidate.train_event.len() as f64;

    for index in 0..candidate.train_event.len() {
        let event = candidate.train_event[index];
        let nonevent = candidate.train_nonevent[index];
        let total = event + nonevent;
        let probability = if mode_target {
            ((event + alpha * prior) / (total + alpha))
                .clamp(f64::EPSILON, 1.0 - f64::EPSILON)
        } else {
            let event_share = (event + alpha) / (total_event + alpha * n_bins);
            let nonevent_share =
                (nonevent + alpha) / (total_nonevent + alpha * n_bins);
            let woe = (event_share / nonevent_share.max(f64::EPSILON))
                .ln()
                .clamp(-woe_clip, woe_clip);
            let logit_prior = (prior / (1.0 - prior)).ln();
            (1.0 / (1.0 + (-(logit_prior + woe).clamp(-35.0, 35.0)).exp()))
                .clamp(f64::EPSILON, 1.0 - f64::EPSILON)
        };
        let valid_event = candidate.valid_event[index];
        let valid_nonevent = candidate.valid_nonevent[index];
        loss -= valid_event * probability.ln()
            + valid_nonevent * (1.0 - probability).ln();
        baseline -= valid_event * prior.ln()
            + valid_nonevent * (1.0 - prior).ln();
    }
    (loss, baseline)
}

fn encoding_map(
    event: &[f64],
    nonevent: &[f64],
    alpha: f64,
    woe_clip: f64,
    mode_target: bool,
) -> (Vec<f64>, f64, f64) {
    let total_event: f64 = event.iter().sum();
    let total_nonevent: f64 = nonevent.iter().sum();
    let total = total_event + total_nonevent;
    let prior = ((total_event + alpha) / (total + 2.0 * alpha))
        .clamp(f64::EPSILON, 1.0 - f64::EPSILON);
    let n_bins = event.len() as f64;

    if mode_target {
        let map = event
            .iter()
            .zip(nonevent)
            .map(|(&e, &ne)| (e + alpha * prior) / (e + ne + alpha))
            .collect();
        return (map, prior, 0.0);
    }

    let mut map = Vec::with_capacity(event.len());
    let mut iv = 0.0;
    for (&e, &ne) in event.iter().zip(nonevent) {
        let event_share = (e + alpha) / (total_event + alpha * n_bins);
        let nonevent_share = (ne + alpha) / (total_nonevent + alpha * n_bins);
        let woe = (event_share / nonevent_share.max(f64::EPSILON))
            .ln()
            .clamp(-woe_clip, woe_clip);
        iv += (event_share - nonevent_share) * woe;
        map.push(woe);
    }
    (map, 0.0, iv.max(0.0))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn full_partition(
    values: &[f64],
    y: &[i8],
    sorted_finite_indices: &[usize],
    requested_bins: usize,
    prebin_count: usize,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, usize, Trend, bool)> {
    let sorted_values: Vec<f64> = sorted_finite_indices
        .iter()
        .map(|&index| values[index])
        .collect();
    let prebin_edges = quantile_edges(&sorted_values, prebin_count.max(requested_bins));
    let prebins = prebin_edges.len() + 1;
    if requested_bins > prebins {
        return None;
    }
    let mut event = vec![0.0; prebins];
    let mut nonevent = vec![0.0; prebins];
    for index in 0..values.len() {
        let value = values[index];
        if !value.is_finite() {
            continue;
        }
        let code = bin_right(&prebin_edges, value);
        if y[index] != 0 {
            event[code] += 1.0;
        } else {
            nonevent[code] += 1.0;
        }
    }
    let mut relaxed = false;
    let partition = best_monotonic_partition(
        &event,
        &nonevent,
        requested_bins,
        min_bin_fraction,
        min_events,
        min_nonevents,
    )
    .or_else(|| {
        relaxed = true;
        best_monotonic_partition(&event, &nonevent, requested_bins, 0.0, 0, 0)
    })?;
    Some((
        cut_edges(&prebin_edges, &partition.segments),
        collapse_counts(&event, &partition.segments),
        collapse_counts(&nonevent, &partition.segments),
        prebins,
        partition.trend,
        relaxed,
    ))
}

fn select_best_candidate(
    folds: &[FoldResult],
    candidate_bins: &[usize],
    alphas: &[f64],
    rows: f64,
    woe_clip: f64,
    bin_penalty: f64,
    mode_target: bool,
) -> Option<(usize, f64, f64, f64, f64)> {
    let mut best: Option<(usize, f64, f64, f64, f64)> = None;
    for &requested in candidate_bins {
        for &alpha in alphas {
            if !alpha.is_finite() || alpha <= 0.0 {
                continue;
            }
            let mut total_loss = 0.0;
            let mut total_baseline = 0.0;
            let mut complete = true;
            for fold in folds {
                let candidate = fold
                    .candidates
                    .iter()
                    .find(|candidate| candidate.finite_bins == requested);
                match candidate {
                    Some(candidate) => {
                        let (loss, baseline) =
                            candidate_loss(candidate, alpha, woe_clip, mode_target);
                        total_loss += loss;
                        total_baseline += baseline;
                    }
                    None => {
                        complete = false;
                        break;
                    }
                }
            }
            if !complete {
                continue;
            }
            let loss = total_loss / rows;
            let baseline = total_baseline / rows;
            let selection = loss + bin_penalty * requested as f64;
            if best
                .as_ref()
                .is_none_or(|(_, _, _, _, best_selection)| selection < *best_selection)
            {
                best = Some((requested, alpha, loss, baseline, selection));
            }
        }
    }
    best
}

pub fn fit_binary(
    values: &[f64],
    y: &[i8],
    fold_ids: &[i32],
    config: OptimalBinningConfig<'_>,
) -> Result<OptimalBinningResult, String> {
    if values.len() != y.len() || values.len() != fold_ids.len() {
        return Err("values, y, and fold_ids must have identical lengths".to_string());
    }
    if values.is_empty() {
        return Err("optimal binning requires at least one row".to_string());
    }
    if config.alphas.is_empty() {
        return Err("at least one smoothing alpha is required".to_string());
    }

    let mut candidate_bins: Vec<usize> = config
        .candidate_bins
        .iter()
        .copied()
        .filter(|&value| value >= 2)
        .collect();
    candidate_bins.sort_unstable();
    candidate_bins.dedup();
    if candidate_bins.is_empty() {
        return Err("at least one candidate bin count >= 2 is required".to_string());
    }

    let mut sorted_finite_indices: Vec<usize> = values
        .iter()
        .enumerate()
        .filter_map(|(index, value)| value.is_finite().then_some(index))
        .collect();
    if sorted_finite_indices.len() < 2 {
        return Err("fewer than two finite observations are available".to_string());
    }
    sorted_finite_indices.par_sort_unstable_by(|&left, &right| {
        values[left]
            .total_cmp(&values[right])
            .then_with(|| left.cmp(&right))
    });

    let n_folds = fold_ids
        .iter()
        .copied()
        .max()
        .ok_or_else(|| "no fold identifiers are available".to_string())?
        + 1;
    if n_folds < 2 {
        return Err("at least two folds are required".to_string());
    }

    let rows = values.len() as f64;

    // Native fast gate: a 2-bin monotonic OOF model over only eight prebins.
    // Weak variables stop here; signal-bearing variables proceed to the full
    // 64-prebin multi-complexity search.
    let screening_prebins = config.prebin_count.min(8).max(2);
    let screening_bins = [2usize];
    let screening_folds: Vec<FoldResult> = (0..n_folds)
        .into_par_iter()
        .map(|fold| {
            fold_result(
                fold,
                values,
                y,
                fold_ids,
                &sorted_finite_indices,
                &screening_bins,
                screening_prebins,
                0.0,
                0,
                0,
            )
        })
        .collect();
    let screening_best = select_best_candidate(
        &screening_folds,
        &screening_bins,
        config.alphas,
        rows,
        config.woe_clip,
        config.bin_penalty,
        config.mode_target,
    );
    let screening_quality = screening_best
        .as_ref()
        .map(|(_, _, loss, baseline, _)| {
            (1.0 - *loss / baseline.max(f64::EPSILON)).max(0.0)
        })
        .unwrap_or(0.0);
    let screened = config.screening_threshold > 0.0
        && screening_quality < config.screening_threshold;

    let (folds, active_candidate_bins, final_prebin_count, selected_best) = if screened {
        (
            screening_folds,
            screening_bins.to_vec(),
            screening_prebins,
            screening_best,
        )
    } else {
        let folds: Vec<FoldResult> = (0..n_folds)
            .into_par_iter()
            .map(|fold| {
                fold_result(
                    fold,
                    values,
                    y,
                    fold_ids,
                    &sorted_finite_indices,
                    &candidate_bins,
                    config.prebin_count,
                    config.min_bin_fraction,
                    config.min_events,
                    config.min_nonevents,
                )
            })
            .collect();
        let best = select_best_candidate(
            &folds,
            &candidate_bins,
            config.alphas,
            rows,
            config.woe_clip,
            config.bin_penalty,
            config.mode_target,
        );
        (folds, candidate_bins.clone(), config.prebin_count, best)
    };

    let (chosen_bins, chosen_alpha, loss, baseline_loss, selection_loss) =
        selected_best.ok_or_else(|| {
            "no complete OOF optimal-binning candidate was feasible".to_string()
        })?;
    let quality = (1.0 - loss / baseline_loss.max(f64::EPSILON)).max(0.0);

    let mut oof = vec![0.0; values.len()];
    let mut guardrails_relaxed = false;
    let mut fold_prebins_min = usize::MAX;
    let mut fold_prebins_max = 0usize;

    for fold in &folds {
        let candidate = fold
            .candidates
            .iter()
            .find(|candidate| candidate.finite_bins == chosen_bins)
            .ok_or_else(|| "chosen candidate is missing from one fold".to_string())?;
        guardrails_relaxed |= candidate.relaxed;
        fold_prebins_min = fold_prebins_min.min(candidate.prebins);
        fold_prebins_max = fold_prebins_max.max(candidate.prebins);
        let (map, _, _) = encoding_map(
            &candidate.train_event,
            &candidate.train_nonevent,
            chosen_alpha,
            config.woe_clip,
            config.mode_target,
        );
        let missing_value = map
            .get(candidate.finite_bins)
            .copied()
            .unwrap_or_else(|| if config.mode_target {
                let total_event: f64 = candidate.train_event.iter().sum();
                let total_nonevent: f64 = candidate.train_nonevent.iter().sum();
                (total_event + chosen_alpha)
                    / (total_event + total_nonevent + 2.0 * chosen_alpha)
            } else {
                0.0
            });
        for index in 0..values.len() {
            if fold_ids[index] != fold.fold {
                continue;
            }
            let value = values[index];
            oof[index] = if value.is_finite() {
                map[bin_right(&candidate.edges, value)]
            } else {
                missing_value
            };
        }
    }

    let (edges, mut full_event, mut full_nonevent, prebins, trend, final_relaxed) =
        full_partition(
            values,
            y,
            &sorted_finite_indices,
            chosen_bins,
            final_prebin_count,
            if screened { 0.0 } else { config.min_bin_fraction },
            if screened { 0 } else { config.min_events },
            if screened { 0 } else { config.min_nonevents },
        )
        .ok_or_else(|| "final optimal-binning partition could not be built".to_string())?;
    guardrails_relaxed |= final_relaxed;

    let any_missing = values.iter().any(|value| !value.is_finite());
    let missing_bin = if any_missing { chosen_bins as isize } else { -1 };
    if any_missing {
        let mut missing_event = 0.0;
        let mut missing_nonevent = 0.0;
        for (&value, &target) in values.iter().zip(y) {
            if !value.is_finite() {
                if target != 0 {
                    missing_event += 1.0;
                } else {
                    missing_nonevent += 1.0;
                }
            }
        }
        full_event.push(missing_event);
        full_nonevent.push(missing_nonevent);
    }

    let (full_encoding, unknown_encoding, information_value) = encoding_map(
        &full_event,
        &full_nonevent,
        chosen_alpha,
        config.woe_clip,
        config.mode_target,
    );

    Ok(OptimalBinningResult {
        edges,
        missing_bin,
        n_bins: chosen_bins + usize::from(any_missing),
        alpha: chosen_alpha,
        full_encoding,
        unknown_encoding,
        oof,
        loss,
        baseline_loss,
        selection_loss,
        quality,
        information_value,
        prebins,
        merge_steps: prebins.saturating_sub(chosen_bins),
        fold_prebins_min: if fold_prebins_min == usize::MAX {
            0
        } else {
            fold_prebins_min
        },
        fold_prebins_max,
        candidate_bins: active_candidate_bins,
        min_bin_fraction: config.min_bin_fraction,
        min_events: config.min_events,
        min_nonevents: config.min_nonevents,
        guardrails_relaxed,
        screened,
        monotonic: true,
        trend: trend.as_str().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::{best_monotonic_partition, fit_binary, OptimalBinningConfig};

    #[test]
    fn monotonic_dp_uses_true_iv_and_builds_requested_bins() {
        let event = vec![1.0, 3.0, 8.0, 20.0, 40.0, 80.0];
        let nonevent = vec![80.0, 60.0, 40.0, 20.0, 8.0, 2.0];
        let partition =
            best_monotonic_partition(&event, &nonevent, 3, 0.0, 0, 0).unwrap();
        assert_eq!(partition.segments.len(), 3);
        assert!(partition.score.is_finite());
        assert!(partition.score > 0.0);
    }

    #[test]
    fn full_fit_is_finite_and_monotonic() {
        let values: Vec<f64> = (0..400).map(|index| index as f64 / 20.0).collect();
        let y: Vec<i8> = (0..400)
            .map(|index| if index % 20 < index / 20 { 1 } else { 0 })
            .collect();
        let fold_ids: Vec<i32> = (0..400).map(|index| index % 5).collect();
        let result = fit_binary(
            &values,
            &y,
            &fold_ids,
            OptimalBinningConfig {
                candidate_bins: &[2, 3, 4],
                alphas: &[0.5, 1.0],
                woe_clip: 8.0,
                bin_penalty: 0.0002,
                prebin_count: 32,
                min_bin_fraction: 0.01,
                min_events: 1,
                min_nonevents: 1,
                screening_threshold: 0.0,
                mode_target: false,
            },
        )
        .unwrap();
        assert!(result.monotonic);
        assert!(result.loss.is_finite());
        assert!(result.information_value.is_finite());
        assert_eq!(result.oof.len(), values.len());
        assert!(result.n_bins >= 2);
    }
}
