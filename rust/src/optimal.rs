//! Fully native leakage-resistant binary optimal binning.
//!
//! Design goals:
//! - sort each feature only once;
//! - derive training-only quantile prebins for every CV fold from that order;
//! - keep all sufficient-statistic aggregation, adjacent merging, WOE, IV,
//!   monotonic trend evaluation and OOF model selection in Rust;
//! - optimize *actual* IV loss, not WOE mislabeled as IV;
//! - evaluate unconstrained, increasing and decreasing monotonic paths and let
//!   OOF log-loss select the best stable representation.

#![allow(clippy::too_many_arguments)]

use rayon::prelude::*;

const SHARED_PREBIN_MIN_ROWS: usize = 100_000;
const SHARED_PREBIN_SAMPLE_SIZE: usize = 65_536;

#[derive(Clone, Debug)]
pub struct NativeOptimalOutput {
    pub edges: Vec<f64>,
    pub missing_bin_index: isize,
    pub n_bins: usize,
    pub alpha: f64,
    pub full_encoding: Vec<f64>,
    pub unknown_encoding: f64,
    pub oof: Vec<f64>,
    pub loss: f64,
    pub baseline_loss: f64,
    pub selection_loss: f64,
    pub quality: f64,
    pub oof_auc: f64,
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
    pub trend: &'static str,
    pub n_unique: usize,
    pub n_missing: usize,
    pub prebin_strategy: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Trend {
    None,
    Increasing,
    Decreasing,
}

impl Trend {
    fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Increasing => "increasing",
            Self::Decreasing => "decreasing",
        }
    }
}

#[derive(Clone, Debug)]
struct Group {
    start: usize,
    end: usize,
    event: f64,
    total: f64,
}

impl Group {
    fn nonevent(&self) -> f64 {
        self.total - self.event
    }

    fn rate(&self) -> f64 {
        if self.total > 0.0 {
            self.event / self.total
        } else {
            0.0
        }
    }
}

#[derive(Clone, Debug)]
struct Partition {
    edges: Vec<f64>,
    groups: Vec<(usize, usize)>,
    finite_bins: usize,
    trend: Trend,
}

#[derive(Clone, Debug)]
struct FoldCandidate {
    edges: Vec<f64>,
    train_event: Vec<f64>,
    train_nonevent: Vec<f64>,
    train_total: Vec<f64>,
    valid_event: Vec<f64>,
    valid_nonevent: Vec<f64>,
    n_bins: usize,
    finite_bins: usize,
    trend: Trend,
}

#[derive(Clone, Debug)]
struct FoldBuild {
    candidates: Vec<FoldCandidate>,
    prebins: usize,
}

#[derive(Clone, Debug)]
struct Best {
    finite_bins: usize,
    alpha: f64,
    loss: f64,
    baseline_loss: f64,
    selection_loss: f64,
    quality: f64,
    oof_auc: f64,
    trend: Trend,
}

fn logit(value: f64) -> f64 {
    let eps = f64::EPSILON;
    let clipped = value.clamp(eps, 1.0 - eps);
    (clipped / (1.0 - clipped)).ln()
}

fn quantile_linear(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let position = (sorted.len() - 1) as f64 * q;
    if position <= 0.0 {
        return sorted[0];
    }
    if position >= (sorted.len() - 1) as f64 {
        return sorted[sorted.len() - 1];
    }
    let lo = position.floor() as usize;
    let gamma = position - lo as f64;
    let left = sorted[lo];
    let right = sorted[lo + 1];
    if gamma >= 0.5 {
        right - (right - left) * (1.0 - gamma)
    } else {
        left + (right - left) * gamma
    }
}

fn quantile_edges(sorted: &[f64], bins: usize) -> Vec<f64> {
    if sorted.len() <= 1 || bins <= 1 || sorted[0] == sorted[sorted.len() - 1] {
        return Vec::new();
    }
    let mut edges = Vec::with_capacity(bins.saturating_sub(1));
    for k in 1..bins {
        let q = k as f64 / bins as f64;
        let edge = quantile_linear(sorted, q);
        if edge.is_finite() {
            edges.push(edge);
        }
    }
    edges.sort_by(f64::total_cmp);
    edges.dedup_by(|left, right| *left == *right);
    edges
}

fn training_rank_global_position(
    total_positions: usize,
    heldout_positions: &[usize],
    rank: usize,
) -> usize {
    let mut low = 0usize;
    let mut high = total_positions;
    while low < high {
        let mid = low + (high - low) / 2;
        let heldout_through_mid = heldout_positions.partition_point(|&pos| pos <= mid);
        let training_through_mid = mid + 1 - heldout_through_mid;
        if training_through_mid > rank {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low.min(total_positions.saturating_sub(1))
}

fn quantile_edges_excluding_fold(
    values: &[f64],
    sorted_finite_indices: &[usize],
    heldout_positions: &[usize],
    bins: usize,
) -> Vec<f64> {
    let train_len = sorted_finite_indices.len().saturating_sub(heldout_positions.len());
    if train_len <= 1 || bins <= 1 {
        return Vec::new();
    }

    let first_pos = training_rank_global_position(
        sorted_finite_indices.len(),
        heldout_positions,
        0,
    );
    let last_pos = training_rank_global_position(
        sorted_finite_indices.len(),
        heldout_positions,
        train_len - 1,
    );
    let first = values[sorted_finite_indices[first_pos]];
    let last = values[sorted_finite_indices[last_pos]];
    if first == last {
        return Vec::new();
    }

    let mut edges = Vec::with_capacity(bins.saturating_sub(1));
    for k in 1..bins {
        let q = k as f64 / bins as f64;
        let position = (train_len - 1) as f64 * q;
        let lo_rank = position.floor() as usize;
        let hi_rank = position.ceil() as usize;
        let gamma = position - lo_rank as f64;
        let lo_pos = training_rank_global_position(
            sorted_finite_indices.len(),
            heldout_positions,
            lo_rank,
        );
        let hi_pos = training_rank_global_position(
            sorted_finite_indices.len(),
            heldout_positions,
            hi_rank,
        );
        let left = values[sorted_finite_indices[lo_pos]];
        let right = values[sorted_finite_indices[hi_pos]];
        let edge = if gamma >= 0.5 {
            right - (right - left) * (1.0 - gamma)
        } else {
            left + (right - left) * gamma
        };
        if edge.is_finite() {
            edges.push(edge);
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

fn groups_from_prebins(event: &[f64], total: &[f64]) -> Vec<Group> {
    event
        .iter()
        .zip(total)
        .enumerate()
        .map(|(index, (&e, &t))| Group {
            start: index,
            end: index,
            event: e,
            total: t,
        })
        .collect()
}

fn merge_groups(left: &Group, right: &Group) -> Group {
    Group {
        start: left.start,
        end: right.end,
        event: left.event + right.event,
        total: left.total + right.total,
    }
}

fn pava(mut groups: Vec<Group>, trend: Trend) -> Vec<Group> {
    if trend == Trend::None {
        return groups;
    }
    let mut i = 0usize;
    while i + 1 < groups.len() {
        let left = groups[i].rate();
        let right = groups[i + 1].rate();
        let violation = match trend {
            Trend::Increasing => left > right,
            Trend::Decreasing => left < right,
            Trend::None => false,
        };
        if violation {
            let merged = merge_groups(&groups[i], &groups[i + 1]);
            groups.splice(i..=i + 1, [merged]);
            i = i.saturating_sub(1);
        } else {
            i += 1;
        }
    }
    groups
}

fn bin_iv(group: &Group, total_event: f64, total_nonevent: f64) -> f64 {
    if total_event <= 0.0 || total_nonevent <= 0.0 {
        return 0.0;
    }
    let event = group.event;
    let nonevent = group.nonevent();
    let pe = if event <= 0.0 {
        0.5 / total_event
    } else {
        event / total_event
    };
    let pn = if nonevent <= 0.0 {
        0.5 / total_nonevent
    } else {
        nonevent / total_nonevent
    };
    let woe = (pe / pn).ln();
    (pe - pn) * woe
}

fn iv_loss(left: &Group, right: &Group, total_event: f64, total_nonevent: f64) -> f64 {
    let merged = merge_groups(left, right);
    bin_iv(left, total_event, total_nonevent)
        + bin_iv(right, total_event, total_nonevent)
        - bin_iv(&merged, total_event, total_nonevent)
}

fn reduce_groups(
    mut groups: Vec<Group>,
    target_bins: usize,
    total_event: f64,
    total_nonevent: f64,
) -> Option<Vec<Group>> {
    if groups.len() < target_bins || target_bins == 0 {
        return None;
    }
    while groups.len() > target_bins {
        let mut best_index = 0usize;
        let mut best_loss = f64::INFINITY;
        for i in 0..groups.len() - 1 {
            let loss = iv_loss(&groups[i], &groups[i + 1], total_event, total_nonevent);
            if loss < best_loss {
                best_loss = loss;
                best_index = i;
            }
        }
        let merged = merge_groups(&groups[best_index], &groups[best_index + 1]);
        groups.splice(best_index..=best_index + 1, [merged]);
    }
    Some(groups)
}

fn partition_edges(base_edges: &[f64], groups: &[Group]) -> Vec<f64> {
    if groups.len() <= 1 {
        return Vec::new();
    }
    groups[..groups.len() - 1]
        .iter()
        .map(|group| base_edges[group.end])
        .collect()
}

#[inline]
fn group_is_stable(
    group: &Group,
    minimum_count: f64,
    min_events: usize,
    min_nonevents: usize,
) -> bool {
    group.total >= minimum_count
        && group.event >= min_events as f64
        && group.nonevent() >= min_nonevents as f64
}

fn stabilize_groups(
    mut groups: Vec<Group>,
    minimum_count: f64,
    min_events: usize,
    min_nonevents: usize,
    total_event: f64,
    total_nonevent: f64,
) -> Vec<Group> {
    while groups.len() > 1 {
        let Some(index) = groups.iter().position(|group| {
            !group_is_stable(group, minimum_count, min_events, min_nonevents)
        }) else {
            break;
        };

        let merge_left = if index > 0 {
            Some(iv_loss(
                &groups[index - 1],
                &groups[index],
                total_event,
                total_nonevent,
            ))
        } else {
            None
        };
        let merge_right = if index + 1 < groups.len() {
            Some(iv_loss(
                &groups[index],
                &groups[index + 1],
                total_event,
                total_nonevent,
            ))
        } else {
            None
        };

        let merge_at = match (merge_left, merge_right) {
            (Some(left), Some(right)) if left <= right => index - 1,
            (Some(_), Some(_)) => index,
            (Some(_), None) => index - 1,
            (None, Some(_)) => index,
            (None, None) => break,
        };
        let merged = merge_groups(&groups[merge_at], &groups[merge_at + 1]);
        groups.splice(merge_at..=merge_at + 1, [merged]);
    }
    groups
}

fn candidate_partitions(
    base_edges: &[f64],
    event: &[f64],
    total: &[f64],
    candidate_bins: &[usize],
    minimum_count: f64,
    min_events: usize,
    min_nonevents: usize,
) -> Vec<Partition> {
    let total_event: f64 = event.iter().sum();
    let total_count: f64 = total.iter().sum();
    let total_nonevent = total_count - total_event;
    let base = groups_from_prebins(event, total);
    let mut output = Vec::new();

    for trend in [Trend::None, Trend::Increasing, Trend::Decreasing] {
        let monotonic = pava(base.clone(), trend);
        let stable = stabilize_groups(
            monotonic,
            minimum_count,
            min_events,
            min_nonevents,
            total_event,
            total_nonevent,
        );
        for &requested in candidate_bins {
            if let Some(groups) = reduce_groups(
                stable.clone(),
                requested,
                total_event,
                total_nonevent,
            ) {
                output.push(Partition {
                    edges: partition_edges(base_edges, &groups),
                    groups: groups.iter().map(|group| (group.start, group.end)).collect(),
                    finite_bins: groups.len(),
                    trend,
                });
            }
        }
    }
    output
}

type Stats = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn collapse_stats(
    base_event: &[f64],
    base_total: &[f64],
    groups: &[(usize, usize)],
    has_missing: bool,
) -> (Vec<f64>, Vec<f64>) {
    let mut event = Vec::with_capacity(groups.len() + usize::from(has_missing));
    let mut total = Vec::with_capacity(groups.len() + usize::from(has_missing));
    for &(start, end) in groups {
        event.push(base_event[start..=end].iter().sum());
        total.push(base_total[start..=end].iter().sum());
    }
    if has_missing {
        let missing = base_event.len() - 1;
        event.push(base_event[missing]);
        total.push(base_total[missing]);
    }
    (event, total)
}

fn aggregate_fold(
    values: &[f64],
    y: &[i8],
    fold_ids: &[i32],
    fold: i32,
    edges: &[f64],
    has_missing: bool,
) -> Stats {
    let finite_bins = edges.len() + 1;
    let n_bins = finite_bins + usize::from(has_missing);
    let mut train_event = vec![0.0; n_bins];
    let mut train_total = vec![0.0; n_bins];
    let mut valid_event = vec![0.0; n_bins];
    let mut valid_total = vec![0.0; n_bins];
    let missing_bin = finite_bins;

    for index in 0..values.len() {
        let value = values[index];
        let code = if value.is_finite() {
            bin_right(edges, value)
        } else if has_missing {
            missing_bin
        } else {
            continue;
        };
        if fold_ids[index] == fold {
            valid_total[code] += 1.0;
            valid_event[code] += f64::from(y[index]);
        } else {
            train_total[code] += 1.0;
            train_event[code] += f64::from(y[index]);
        }
    }
    (train_event, train_total, valid_event, valid_total)
}

fn fold_build(
    values: &[f64],
    y: &[i8],
    fold_ids: &[i32],
    sorted_finite_indices: &[usize],
    heldout_positions: &[usize],
    fold: i32,
    prebin_count: usize,
    candidate_bins: &[usize],
    has_missing: bool,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
) -> FoldBuild {
    let base_edges = quantile_edges_excluding_fold(
        values,
        sorted_finite_indices,
        heldout_positions,
        prebin_count.max(2),
    );
    let prebins = base_edges.len() + 1;
    let (base_event, base_total, base_valid_event, base_valid_total) =
        aggregate_fold(values, y, fold_ids, fold, &base_edges, has_missing);
    let finite_event = &base_event[..prebins];
    let finite_total = &base_total[..prebins];

    let train_rows = fold_ids.iter().filter(|&&id| id != fold).count() as f64;
    let minimum_count = (min_bin_fraction * train_rows).max(1.0);
    let partitions = candidate_partitions(
        &base_edges,
        finite_event,
        finite_total,
        candidate_bins,
        minimum_count,
        min_events,
        min_nonevents,
    );
    let mut candidates = Vec::new();

    for partition in partitions {
        let (train_event, train_total) = collapse_stats(
            &base_event,
            &base_total,
            &partition.groups,
            has_missing,
        );
        let (valid_event, valid_total) = collapse_stats(
            &base_valid_event,
            &base_valid_total,
            &partition.groups,
            has_missing,
        );
        let finite_bins = partition.finite_bins;
        debug_assert!((0..finite_bins).all(|bin| {
            let total = train_total[bin];
            let event = train_event[bin];
            let nonevent = total - event;
            total >= minimum_count
                && event >= min_events as f64
                && nonevent >= min_nonevents as f64
        }));
        let train_nonevent: Vec<f64> = train_total
            .iter()
            .zip(&train_event)
            .map(|(&t, &e)| t - e)
            .collect();
        let valid_nonevent: Vec<f64> = valid_total
            .iter()
            .zip(&valid_event)
            .map(|(&t, &e)| t - e)
            .collect();
        candidates.push(FoldCandidate {
            edges: partition.edges,
            train_event,
            train_nonevent,
            train_total,
            valid_event,
            valid_nonevent,
            n_bins: finite_bins + usize::from(has_missing),
            finite_bins,
            trend: partition.trend,
        });
    }

    FoldBuild {
        candidates,
        prebins,
    }
}

fn find_candidate(
    fold: &FoldBuild,
    finite_bins: usize,
    trend: Trend,
) -> Option<&FoldCandidate> {
    fold.candidates
        .iter()
        .find(|candidate| candidate.finite_bins == finite_bins && candidate.trend == trend)
}

fn score_candidate(
    folds: &[FoldBuild],
    finite_bins: usize,
    trend: Trend,
    alpha: f64,
    woe_clip: f64,
    mode_target: bool,
    n_rows: usize,
    bin_penalty: f64,
) -> Option<Best> {
    let eps = f64::EPSILON;
    let mut total_loss = 0.0;
    let mut total_baseline = 0.0;
    let mut ranking_bins: Vec<(f64, f64, f64)> = Vec::new();

    for fold in folds {
        let part = find_candidate(fold, finite_bins, trend)?;
        let total_event: f64 = part.train_event.iter().sum();
        let total_nonevent: f64 = part.train_nonevent.iter().sum();
        let total_train = total_event + total_nonevent;
        let prior = ((total_event + alpha) / (total_train + 2.0 * alpha))
            .clamp(eps, 1.0 - eps);
        let prior_logit = logit(prior);

        for bin in 0..part.n_bins {
            let (ranking_score, probability) = if mode_target {
                let value =
                    (part.train_event[bin] + alpha * prior) / (part.train_total[bin] + alpha);
                (value, value.clamp(eps, 1.0 - eps))
            } else {
                let pe = (part.train_event[bin] + alpha)
                    / (total_event + alpha * part.n_bins as f64);
                let pn = (part.train_nonevent[bin] + alpha)
                    / (total_nonevent + alpha * part.n_bins as f64);
                let woe = (pe / pn).ln().clamp(-woe_clip, woe_clip);
                let probability = (1.0
                    / (1.0 + (-(prior_logit + woe).clamp(-35.0, 35.0)).exp()))
                .clamp(eps, 1.0 - eps);
                (woe, probability)
            };
            ranking_bins.push((
                ranking_score,
                part.valid_event[bin],
                part.valid_nonevent[bin],
            ));
            total_loss -= part.valid_event[bin] * probability.ln()
                + part.valid_nonevent[bin] * (1.0 - probability).ln();
            total_baseline -= part.valid_event[bin] * prior.ln()
                + part.valid_nonevent[bin] * (1.0 - prior).ln();
        }
    }

    let rows = n_rows.max(1) as f64;
    let loss = total_loss / rows;
    let baseline_loss = total_baseline / rows;
    let selection_loss = loss + bin_penalty * finite_bins as f64;
    let quality = (1.0 - loss / baseline_loss.max(eps)).max(0.0);

    ranking_bins.sort_by(|left, right| left.0.total_cmp(&right.0));
    let total_event: f64 = ranking_bins.iter().map(|row| row.1).sum();
    let total_nonevent: f64 = ranking_bins.iter().map(|row| row.2).sum();
    let mut cumulative_nonevent = 0.0;
    let mut concordant = 0.0;
    let mut index = 0usize;
    while index < ranking_bins.len() {
        let score = ranking_bins[index].0;
        let mut tied_event = 0.0;
        let mut tied_nonevent = 0.0;
        while index < ranking_bins.len() && ranking_bins[index].0 == score {
            tied_event += ranking_bins[index].1;
            tied_nonevent += ranking_bins[index].2;
            index += 1;
        }
        concordant +=
            tied_event * (cumulative_nonevent + 0.5 * tied_nonevent);
        cumulative_nonevent += tied_nonevent;
    }
    let raw_auc = if total_event > 0.0 && total_nonevent > 0.0 {
        concordant / (total_event * total_nonevent)
    } else {
        0.5
    };
    let oof_auc = raw_auc.max(1.0 - raw_auc);

    Some(Best {
        finite_bins,
        alpha,
        loss,
        baseline_loss,
        selection_loss,
        quality,
        oof_auc,
        trend,
    })
}


fn sampled_sorted_finite(
    values: &[f64],
    capacity: usize,
) -> (Vec<f64>, usize, usize, usize) {
    let finite_count = values.iter().filter(|value| value.is_finite()).count();
    let n_missing = values.len().saturating_sub(finite_count);
    if finite_count == 0 {
        return (Vec::new(), 0, n_missing, 0);
    }
    let target = finite_count.min(capacity.max(2));
    let mut sample = Vec::with_capacity(target);
    let mut finite_rank = 0usize;
    let mut next_sample = 0usize;
    for &value in values {
        if !value.is_finite() {
            continue;
        }
        while next_sample < target
            && finite_rank * target >= next_sample * finite_count
        {
            sample.push(value);
            next_sample += 1;
        }
        finite_rank += 1;
        if sample.len() >= target {
            break;
        }
    }
    if sample.len() < target {
        for &value in values.iter().rev() {
            if value.is_finite() {
                sample.push(value);
                if sample.len() >= target {
                    break;
                }
            }
        }
    }
    sample.truncate(target);
    sample.par_sort_unstable_by(f64::total_cmp);
    let sample_unique = if sample.is_empty() {
        0
    } else {
        1 + sample.windows(2).filter(|pair| pair[0] != pair[1]).count()
    };
    let n_unique = if sample_unique <= 1 {
        sample_unique
    } else if sample_unique * 4 < sample.len() {
        sample_unique
    } else {
        ((sample_unique as f64 / sample.len() as f64) * finite_count as f64)
            .round()
            .clamp(sample_unique as f64, finite_count as f64) as usize
    };
    (sample, finite_count, n_missing, n_unique)
}

fn shared_fold_builds(
    values: &[f64],
    y: &[i8],
    fold_ids: &[i32],
    n_folds: usize,
    base_edges: &[f64],
    candidate_bins: &[usize],
    has_missing: bool,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
) -> (Vec<FoldBuild>, Vec<f64>, Vec<f64>) {
    let prebins = base_edges.len() + 1;
    let n_bins = prebins + usize::from(has_missing);
    let mut fold_event = vec![vec![0.0_f64; n_bins]; n_folds];
    let mut fold_total = vec![vec![0.0_f64; n_bins]; n_folds];

    for row in 0..values.len() {
        let fold = fold_ids[row] as usize;
        let code = if values[row].is_finite() {
            bin_right(base_edges, values[row])
        } else if has_missing {
            prebins
        } else {
            continue;
        };
        fold_total[fold][code] += 1.0;
        fold_event[fold][code] += f64::from(y[row]);
    }

    let mut full_event = vec![0.0_f64; n_bins];
    let mut full_total = vec![0.0_f64; n_bins];
    for fold in 0..n_folds {
        for bin in 0..n_bins {
            full_event[bin] += fold_event[fold][bin];
            full_total[bin] += fold_total[fold][bin];
        }
    }

    let folds = (0..n_folds)
        .into_par_iter()
        .map(|fold| {
            let train_event: Vec<f64> = full_event
                .iter()
                .zip(&fold_event[fold])
                .map(|(&full, &heldout)| full - heldout)
                .collect();
            let train_total: Vec<f64> = full_total
                .iter()
                .zip(&fold_total[fold])
                .map(|(&full, &heldout)| full - heldout)
                .collect();
            let train_rows: f64 = train_total.iter().sum();
            let minimum_count = (min_bin_fraction * train_rows).max(1.0);
            let partitions = candidate_partitions(
                base_edges,
                &train_event[..prebins],
                &train_total[..prebins],
                candidate_bins,
                minimum_count,
                min_events,
                min_nonevents,
            );
            let mut candidates = Vec::with_capacity(partitions.len());
            for partition in partitions {
                let (candidate_train_event, candidate_train_total) = collapse_stats(
                    &train_event,
                    &train_total,
                    &partition.groups,
                    has_missing,
                );
                let (valid_event, valid_total) = collapse_stats(
                    &fold_event[fold],
                    &fold_total[fold],
                    &partition.groups,
                    has_missing,
                );
                let train_nonevent: Vec<f64> = candidate_train_total
                    .iter()
                    .zip(&candidate_train_event)
                    .map(|(&total, &event)| total - event)
                    .collect();
                let valid_nonevent: Vec<f64> = valid_total
                    .iter()
                    .zip(&valid_event)
                    .map(|(&total, &event)| total - event)
                    .collect();
                candidates.push(FoldCandidate {
                    edges: partition.edges,
                    train_event: candidate_train_event,
                    train_nonevent,
                    train_total: candidate_train_total,
                    valid_event,
                    valid_nonevent,
                    n_bins: partition.finite_bins + usize::from(has_missing),
                    finite_bins: partition.finite_bins,
                    trend: partition.trend,
                });
            }
            FoldBuild {
                candidates,
                prebins,
            }
        })
        .collect();
    (folds, full_event, full_total)
}

fn choose_best_candidate(
    folds: &[FoldBuild],
    candidates: &[usize],
    alphas: &[f64],
    woe_clip: f64,
    mode_target: bool,
    n_rows: usize,
    bin_penalty: f64,
) -> Option<Best> {
    let mut best: Option<Best> = None;
    for &finite_bins in candidates {
        for trend in [Trend::None, Trend::Increasing, Trend::Decreasing] {
            for &alpha in alphas {
                if alpha <= 0.0 {
                    continue;
                }
                let Some(score) = score_candidate(
                    folds,
                    finite_bins,
                    trend,
                    alpha,
                    woe_clip,
                    mode_target,
                    n_rows,
                    bin_penalty,
                ) else {
                    continue;
                };
                let replace = match best.as_ref() {
                    None => true,
                    Some(current) => {
                        let calibration_tolerance =
                            (current.baseline_loss * 0.0005).max(1e-5);
                        score.selection_loss
                            < current.selection_loss - calibration_tolerance
                            || (
                                (score.selection_loss - current.selection_loss).abs()
                                    <= calibration_tolerance
                                    && score.oof_auc > current.oof_auc
                            )
                    }
                };
                if replace {
                    best = Some(score);
                }
            }
        }
    }
    best
}

fn fit_shared_prebins(
    values: &[f64],
    y: &[i8],
    fold_ids: &[i32],
    candidates: &[usize],
    alphas: &[f64],
    woe_clip: f64,
    bin_penalty: f64,
    prebin_count: usize,
    has_missing: bool,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
    mode_target: bool,
    output_rows: Option<&[usize]>,
    relaxed: bool,
    n_folds: usize,
) -> Result<NativeOptimalOutput, String> {
    let (sample, finite_count, n_missing, n_unique) =
        sampled_sorted_finite(values, SHARED_PREBIN_SAMPLE_SIZE);
    if finite_count == 0 {
        return Err("optimal binning requires at least one finite row".to_string());
    }
    let base_edges = quantile_edges(&sample, prebin_count.max(2));
    let prebins = base_edges.len() + 1;
    let (folds, full_event_base, full_total_base) = shared_fold_builds(
        values,
        y,
        fold_ids,
        n_folds,
        &base_edges,
        candidates,
        has_missing,
        min_bin_fraction,
        min_events,
        min_nonevents,
    );

    let best = match choose_best_candidate(
        &folds,
        candidates,
        alphas,
        woe_clip,
        mode_target,
        values.len(),
        bin_penalty,
    ) {
        Some(best) => best,
        None if !relaxed && (min_bin_fraction > 0.0 || min_events > 0 || min_nonevents > 0) => {
            return fit_shared_prebins(
                values,
                y,
                fold_ids,
                candidates,
                alphas,
                woe_clip,
                bin_penalty,
                prebin_count,
                has_missing,
                0.0,
                0,
                0,
                mode_target,
                output_rows,
                true,
                n_folds,
            );
        }
        None => {
            return Err(
                "shared-prebin optimal binning could not build a complete OOF candidate"
                    .to_string(),
            )
        }
    };

    let mut fold_states: Vec<(Vec<f64>, Vec<f64>, usize)> =
        Vec::with_capacity(n_folds);
    for fold in &folds {
        let part = find_candidate(fold, best.finite_bins, best.trend)
            .ok_or_else(|| "chosen candidate missing from a fold".to_string())?;
        let (map, _, _) = mapping(
            &part.train_event,
            &part.train_nonevent,
            &part.train_total,
            best.alpha,
            woe_clip,
            mode_target,
        );
        fold_states.push((part.edges.clone(), map, part.finite_bins));
    }

    let mut oof = vec![0.0_f64; values.len()];
    for row in 0..values.len() {
        let fold = fold_ids[row] as usize;
        let (edges, map, finite_bins) = &fold_states[fold];
        let code = if values[row].is_finite() {
            bin_right(edges, values[row])
        } else if has_missing {
            *finite_bins
        } else {
            continue;
        };
        oof[row] = map[code];
    }

    let full_minimum_count = (min_bin_fraction * values.len() as f64).max(1.0);
    let partitions = candidate_partitions(
        &base_edges,
        &full_event_base[..prebins],
        &full_total_base[..prebins],
        &[best.finite_bins.min(prebins)],
        full_minimum_count,
        min_events,
        min_nonevents,
    );
    let partition = partitions
        .iter()
        .find(|partition| partition.trend == best.trend)
        .or_else(|| partitions.iter().find(|partition| partition.trend == Trend::None))
        .ok_or_else(|| "could not build final shared-prebin partition".to_string())?;

    let (full_event, full_total) = collapse_stats(
        &full_event_base,
        &full_total_base,
        &partition.groups,
        has_missing,
    );
    let full_nonevent: Vec<f64> = full_total
        .iter()
        .zip(&full_event)
        .map(|(&total, &event)| total - event)
        .collect();
    let (full_encoding, unknown_encoding, information_value) = mapping(
        &full_event,
        &full_nonevent,
        &full_total,
        best.alpha,
        woe_clip,
        mode_target,
    );
    let finite_bins = partition.finite_bins;
    let output_oof = match output_rows {
        Some(rows) => rows
            .iter()
            .map(|&row| oof.get(row).copied().unwrap_or(0.0))
            .collect(),
        None => oof,
    };

    Ok(NativeOptimalOutput {
        edges: partition.edges.clone(),
        missing_bin_index: if has_missing { finite_bins as isize } else { -1 },
        n_bins: finite_bins + usize::from(has_missing),
        alpha: best.alpha,
        full_encoding,
        unknown_encoding,
        oof: output_oof,
        loss: best.loss,
        baseline_loss: best.baseline_loss,
        selection_loss: best.selection_loss,
        quality: best.quality,
        oof_auc: best.oof_auc,
        information_value,
        prebins,
        merge_steps: prebins.saturating_sub(finite_bins),
        fold_prebins_min: prebins,
        fold_prebins_max: prebins,
        candidate_bins: candidates.to_vec(),
        min_bin_fraction,
        min_events,
        min_nonevents,
        guardrails_relaxed: relaxed,
        trend: best.trend.name(),
        n_unique,
        n_missing,
        prebin_strategy: "shared_sampled_target_free",
    })
}

fn mapping(
    event: &[f64],
    nonevent: &[f64],
    total: &[f64],
    alpha: f64,
    woe_clip: f64,
    mode_target: bool,
) -> (Vec<f64>, f64, f64) {
    let n_bins = event.len();
    let total_event: f64 = event.iter().sum();
    let total_nonevent: f64 = nonevent.iter().sum();
    let total_train = total_event + total_nonevent;
    let prior = (total_event + alpha) / (total_train + 2.0 * alpha);
    let mut out = vec![0.0; n_bins];
    let mut information_value = 0.0;

    if mode_target {
        for bin in 0..n_bins {
            out[bin] = (event[bin] + alpha * prior) / (total[bin] + alpha);
        }
        return (out, prior, 0.0);
    }

    for bin in 0..n_bins {
        let pe = (event[bin] + alpha) / (total_event + alpha * n_bins as f64);
        let pn = (nonevent[bin] + alpha) / (total_nonevent + alpha * n_bins as f64);
        let woe = (pe / pn).ln().clamp(-woe_clip, woe_clip);
        out[bin] = if total[bin] > 0.0 { woe } else { 0.0 };
        information_value += (pe - pn) * woe;
    }
    (out, 0.0, information_value.max(0.0))
}

fn fit_impl(
    values: &[f64],
    y: &[i8],
    fold_ids: &[i32],
    candidate_bins: &[usize],
    alphas: &[f64],
    woe_clip: f64,
    bin_penalty: f64,
    prebin_count: usize,
    has_missing: bool,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
    mode_target: bool,
    output_rows: Option<&[usize]>,
    relaxed: bool,
    allow_null_model: bool,
) -> Result<NativeOptimalOutput, String> {
    if values.len() != y.len() || values.len() != fold_ids.len() {
        return Err("values, y and fold_ids must have identical lengths".to_string());
    }
    if values.is_empty() {
        return Err("optimal binning requires at least one row".to_string());
    }
    if y.iter().any(|&value| value != 0 && value != 1) {
        return Err("native optimal binning requires binary y encoded as 0/1".to_string());
    }
    let max_fold = *fold_ids
        .iter()
        .max()
        .ok_or_else(|| "fold_ids cannot be empty".to_string())?;
    if max_fold < 1 || fold_ids.iter().any(|&fold| fold < 0) {
        return Err("fold_ids must contain at least two non-negative folds".to_string());
    }
    let n_folds = max_fold as usize + 1;

    // Search informative partitions first. The one-bin null model is a
    // last-resort OOF fallback only after a relaxed k>=2 search also fails.
    // Mixing k=1 into the main grid can make a perfectly stable null model
    // suppress deterministic or near-separable signals whose edge bins violate
    // event/non-event floors.
    let mut candidates: Vec<usize> = if allow_null_model {
        vec![1]
    } else {
        candidate_bins
            .iter()
            .copied()
            .filter(|&value| value >= 2)
            .collect()
    };
    candidates.sort_unstable();
    candidates.dedup();

    if values.len() >= SHARED_PREBIN_MIN_ROWS {
        return fit_shared_prebins(
            values,
            y,
            fold_ids,
            &candidates,
            alphas,
            woe_clip,
            bin_penalty,
            prebin_count,
            has_missing,
            min_bin_fraction,
            min_events,
            min_nonevents,
            mode_target,
            output_rows,
            relaxed,
            n_folds,
        );
    }

    let mut sorted_finite_indices: Vec<usize> = values
        .iter()
        .enumerate()
        .filter_map(|(index, value)| value.is_finite().then_some(index))
        .collect();
    sorted_finite_indices.par_sort_unstable_by(|&left, &right| {
        values[left].total_cmp(&values[right])
    });
    let n_missing = values.len().saturating_sub(sorted_finite_indices.len());
    let n_unique = if sorted_finite_indices.is_empty() {
        0
    } else {
        1 + sorted_finite_indices
            .windows(2)
            .filter(|pair| values[pair[0]] != values[pair[1]])
            .count()
    };

    let mut heldout_positions: Vec<Vec<usize>> = vec![Vec::new(); n_folds];
    for (position, &row) in sorted_finite_indices.iter().enumerate() {
        heldout_positions[fold_ids[row] as usize].push(position);
    }

    let folds: Vec<FoldBuild> = (0..n_folds)
        .into_par_iter()
        .map(|fold| {
            fold_build(
                values,
                y,
                fold_ids,
                &sorted_finite_indices,
                &heldout_positions[fold],
                fold as i32,
                prebin_count,
                &candidates,
                has_missing,
                min_bin_fraction,
                min_events,
                min_nonevents,
            )
        })
        .collect();

    let best = match choose_best_candidate(
        &folds,
        &candidates,
        alphas,
        woe_clip,
        mode_target,
        values.len(),
        bin_penalty,
    ) {
        Some(best) => best,
        None if !relaxed && (min_bin_fraction > 0.0 || min_events > 0 || min_nonevents > 0) => {
            return fit_impl(
                values,
                y,
                fold_ids,
                candidate_bins,
                alphas,
                woe_clip,
                bin_penalty,
                prebin_count,
                has_missing,
                0.0,
                0,
                0,
                mode_target,
                output_rows,
                true,
                false,
            );
        }
        None if !allow_null_model => {
            return fit_impl(
                values,
                y,
                fold_ids,
                &[1],
                alphas,
                woe_clip,
                bin_penalty,
                prebin_count,
                has_missing,
                0.0,
                0,
                0,
                mode_target,
                output_rows,
                true,
                true,
            );
        }
        None => return Err("native optimal binning could not build even the one-bin OOF fallback".to_string()),
    };

    let mut fold_states: Vec<(Vec<f64>, Vec<f64>, usize)> =
        Vec::with_capacity(n_folds);
    for fold in folds.iter().take(n_folds) {
        let part = find_candidate(fold, best.finite_bins, best.trend)
            .ok_or_else(|| "chosen candidate missing from a fold".to_string())?;
        let (map, _, _) = mapping(
            &part.train_event,
            &part.train_nonevent,
            &part.train_total,
            best.alpha,
            woe_clip,
            mode_target,
        );
        fold_states.push((part.edges.clone(), map, part.finite_bins));
    }

    let mut oof = vec![0.0; values.len()];
    for row in 0..values.len() {
        let fold = fold_ids[row] as usize;
        let (edges, map, finite_bins) = &fold_states[fold];
        let code = if values[row].is_finite() {
            bin_right(edges, values[row])
        } else if has_missing {
            *finite_bins
        } else {
            continue;
        };
        oof[row] = map[code];
    }

    let final_sorted: Vec<f64> = sorted_finite_indices
        .iter()
        .map(|&index| values[index])
        .collect();
    let base_edges = quantile_edges(&final_sorted, prebin_count.max(2));
    let final_prebins = base_edges.len() + 1;
    let all_fold = vec![1_i32; values.len()];
    let (base_event, base_total, _, _) =
        aggregate_fold(values, y, &all_fold, 0, &base_edges, has_missing);
    let full_minimum_count = (min_bin_fraction * values.len() as f64).max(1.0);
    let partitions = candidate_partitions(
        &base_edges,
        &base_event[..final_prebins],
        &base_total[..final_prebins],
        &[best.finite_bins.min(final_prebins)],
        full_minimum_count,
        min_events,
        min_nonevents,
    );
    let partition = partitions
        .into_iter()
        .find(|part| part.trend == best.trend)
        .or_else(|| {
            candidate_partitions(
                &base_edges,
                &base_event[..final_prebins],
                &base_total[..final_prebins],
                &[best.finite_bins.min(final_prebins)],
                full_minimum_count,
                min_events,
                min_nonevents,
            )
            .into_iter()
            .find(|part| part.trend == Trend::None)
        })
        .ok_or_else(|| "could not build final native partition".to_string())?;

    let finite_bins = partition.finite_bins;
    let n_bins = finite_bins + usize::from(has_missing);
    let mut full_event = vec![0.0; n_bins];
    let mut full_total = vec![0.0; n_bins];
    for row in 0..values.len() {
        let code = if values[row].is_finite() {
            bin_right(&partition.edges, values[row])
        } else if has_missing {
            finite_bins
        } else {
            continue;
        };
        full_total[code] += 1.0;
        full_event[code] += f64::from(y[row]);
    }
    let full_nonevent: Vec<f64> = full_total
        .iter()
        .zip(&full_event)
        .map(|(&total, &event)| total - event)
        .collect();
    let (full_encoding, unknown_encoding, information_value) = mapping(
        &full_event,
        &full_nonevent,
        &full_total,
        best.alpha,
        woe_clip,
        mode_target,
    );

    let output_oof = match output_rows {
        Some(rows) => rows
            .iter()
            .map(|&row| oof.get(row).copied().unwrap_or(0.0))
            .collect(),
        None => oof,
    };

    let fold_prebins_min = folds.iter().map(|fold| fold.prebins).min().unwrap_or(0);
    let fold_prebins_max = folds.iter().map(|fold| fold.prebins).max().unwrap_or(0);

    Ok(NativeOptimalOutput {
        edges: partition.edges,
        missing_bin_index: if has_missing { finite_bins as isize } else { -1 },
        n_bins,
        alpha: best.alpha,
        full_encoding,
        unknown_encoding,
        oof: output_oof,
        loss: best.loss,
        baseline_loss: best.baseline_loss,
        selection_loss: best.selection_loss,
        quality: best.quality,
        oof_auc: best.oof_auc,
        information_value,
        prebins: final_prebins,
        merge_steps: final_prebins.saturating_sub(finite_bins),
        fold_prebins_min,
        fold_prebins_max,
        candidate_bins: candidates,
        min_bin_fraction,
        min_events,
        min_nonevents,
        guardrails_relaxed: relaxed,
        trend: best.trend.name(),
        n_unique,
        n_missing,
        prebin_strategy: "fold_exact",
    })
}

#[allow(clippy::too_many_arguments)]
pub fn fit_binary_optimal(
    values: &[f64],
    y: &[i8],
    fold_ids: &[i32],
    candidate_bins: &[usize],
    alphas: &[f64],
    woe_clip: f64,
    bin_penalty: f64,
    prebin_count: usize,
    has_missing: bool,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
    mode_target: bool,
    output_rows: Option<&[usize]>,
) -> Result<NativeOptimalOutput, String> {
    fit_impl(
        values,
        y,
        fold_ids,
        candidate_bins,
        alphas,
        woe_clip,
        bin_penalty,
        prebin_count,
        has_missing,
        min_bin_fraction,
        min_events,
        min_nonevents,
        mode_target,
        output_rows,
        false,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::fit_binary_optimal;

    #[test]
    fn native_engine_returns_finite_oof_and_correct_iv() {
        let values: Vec<f64> = (0..2000).map(|i| i as f64 / 100.0).collect();
        let y: Vec<i8> = values.iter().map(|&x| i8::from(x > 10.0)).collect();
        let folds: Vec<i32> = (0..2000).map(|i| i % 5).collect();
        let result = fit_binary_optimal(
            &values,
            &y,
            &folds,
            &[2, 3, 4, 6, 8],
            &[0.5, 2.0],
            8.0,
            0.0002,
            64,
            false,
            0.01,
            5,
            5,
            false,
            None,
        )
        .expect("native fit should succeed");
        assert!(result.loss.is_finite());
        assert!(result.information_value.is_finite());
        assert!(result.information_value > 0.0);
        assert!(result.oof.iter().all(|value| value.is_finite()));
        assert!(matches!(
            result.trend,
            "none" | "increasing" | "decreasing"
        ));
    }
}
