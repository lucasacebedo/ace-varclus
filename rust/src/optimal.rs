//! Fully native leakage-resistant binary optimal binning.
//!
//! Design goals:
//! - bound quantile sorting to a deterministic target-free sample;
//! - derive training-only quantile prebins for every CV fold from that order;
//! - scan full rows once for all fold prebin statistics, then operate on tiny states;
//! - keep all sufficient-statistic aggregation, adjacent merging, WOE, IV,
//!   monotonic trend evaluation and OOF model selection in Rust;
//! - optimize *actual* IV loss, not WOE mislabeled as IV;
//! - evaluate unconstrained, increasing and decreasing monotonic paths and let
//!   OOF log-loss select the best stable representation.

#![allow(clippy::too_many_arguments)]

use rayon::prelude::*;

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

const MAX_QUANTILE_SAMPLE: usize = 65_536;

fn gcd(mut left: usize, mut right: usize) -> usize {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

fn deterministic_finite_sample(values: &[f64], limit: usize) -> Vec<usize> {
    if values.len() <= limit {
        return values
            .iter()
            .enumerate()
            .filter_map(|(index, value)| value.is_finite().then_some(index))
            .collect();
    }

    let n = values.len();
    let mut step = 0x9E3779B97F4A7C15usize % n;
    step |= 1;
    while gcd(step, n) != 1 {
        step = (step + 2) % n;
        if step == 0 {
            step = 1;
        }
    }

    let mut index = (n / 2).wrapping_add(0x9E37usize) % n;
    let mut sample = Vec::with_capacity(limit);
    for _ in 0..n {
        if values[index].is_finite() {
            sample.push(index);
            if sample.len() == limit {
                break;
            }
        }
        index = (index + step) % n;
    }
    sample
}

fn count_unique_sorted(values: &[f64]) -> usize {
    if values.is_empty() {
        0
    } else {
        1 + values.windows(2).filter(|pair| pair[0] != pair[1]).count()
    }
}

fn sampled_quantile_edges(
    values: &[f64],
    fold_ids: &[i32],
    n_folds: usize,
    prebin_count: usize,
) -> (Vec<Vec<f64>>, Vec<f64>, usize, usize) {
    let sample_indices = deterministic_finite_sample(values, MAX_QUANTILE_SAMPLE);
    let mut all_values = sample_indices
        .iter()
        .map(|&index| values[index])
        .collect::<Vec<_>>();
    all_values.sort_by(f64::total_cmp);
    let sample_unique = count_unique_sorted(&all_values);
    let final_edges = quantile_edges(&all_values, prebin_count.max(2));

    let fold_edges = (0..n_folds)
        .into_par_iter()
        .map(|fold| {
            let mut training = sample_indices
                .iter()
                .filter_map(|&index| {
                    (fold_ids[index] != fold as i32).then_some(values[index])
                })
                .collect::<Vec<_>>();
            training.sort_by(f64::total_cmp);
            quantile_edges(&training, prebin_count.max(2))
        })
        .collect();

    (fold_edges, final_edges, sample_indices.len(), sample_unique)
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

#[derive(Clone)]
struct PrebinAccumulator {
    train_event: Vec<f64>,
    train_total: Vec<f64>,
    valid_event: Vec<f64>,
    valid_total: Vec<f64>,
    full_event: Vec<f64>,
    full_total: Vec<f64>,
}

impl PrebinAccumulator {
    fn new(fold_cells: usize, full_bins: usize) -> Self {
        Self {
            train_event: vec![0.0; fold_cells],
            train_total: vec![0.0; fold_cells],
            valid_event: vec![0.0; fold_cells],
            valid_total: vec![0.0; fold_cells],
            full_event: vec![0.0; full_bins],
            full_total: vec![0.0; full_bins],
        }
    }

    fn merge(mut self, other: Self) -> Self {
        for (left, right) in self.train_event.iter_mut().zip(other.train_event) {
            *left += right;
        }
        for (left, right) in self.train_total.iter_mut().zip(other.train_total) {
            *left += right;
        }
        for (left, right) in self.valid_event.iter_mut().zip(other.valid_event) {
            *left += right;
        }
        for (left, right) in self.valid_total.iter_mut().zip(other.valid_total) {
            *left += right;
        }
        for (left, right) in self.full_event.iter_mut().zip(other.full_event) {
            *left += right;
        }
        for (left, right) in self.full_total.iter_mut().zip(other.full_total) {
            *left += right;
        }
        self
    }
}

fn aggregate_all_prebins(
    values: &[f64],
    y: &[i8],
    fold_ids: &[i32],
    fold_edges: &[Vec<f64>],
    final_edges: &[f64],
    has_missing: bool,
) -> (Vec<Stats>, Vec<f64>, Vec<f64>) {
    let fold_bins = fold_edges
        .iter()
        .map(|edges| edges.len() + 1 + usize::from(has_missing))
        .collect::<Vec<_>>();
    let mut offsets = Vec::with_capacity(fold_bins.len() + 1);
    offsets.push(0usize);
    for bins in &fold_bins {
        offsets.push(offsets.last().copied().unwrap_or(0) + bins);
    }
    let fold_cells = *offsets.last().unwrap_or(&0);
    let full_bins = final_edges.len() + 1 + usize::from(has_missing);
    const CHUNK_ROWS: usize = 16_384;

    let accumulated = values
        .par_chunks(CHUNK_ROWS)
        .enumerate()
        .fold(
            || PrebinAccumulator::new(fold_cells, full_bins),
            |mut local, (chunk_index, chunk)| {
                let start = chunk_index * CHUNK_ROWS;
                for (offset, &value) in chunk.iter().enumerate() {
                    let row = start + offset;
                    let event = f64::from(y[row]);
                    let row_fold = fold_ids[row] as usize;

                    for (fold, edges) in fold_edges.iter().enumerate() {
                        let finite_bins = edges.len() + 1;
                        let code = if value.is_finite() {
                            bin_right(edges, value)
                        } else if has_missing {
                            finite_bins
                        } else {
                            continue;
                        };
                        let index = offsets[fold] + code;
                        if row_fold == fold {
                            local.valid_total[index] += 1.0;
                            local.valid_event[index] += event;
                        } else {
                            local.train_total[index] += 1.0;
                            local.train_event[index] += event;
                        }
                    }

                    let final_finite_bins = final_edges.len() + 1;
                    let final_code = if value.is_finite() {
                        bin_right(final_edges, value)
                    } else if has_missing {
                        final_finite_bins
                    } else {
                        continue;
                    };
                    local.full_total[final_code] += 1.0;
                    local.full_event[final_code] += event;
                }
                local
            },
        )
        .reduce(
            || PrebinAccumulator::new(fold_cells, full_bins),
            PrebinAccumulator::merge,
        );

    let mut folds = Vec::with_capacity(fold_edges.len());
    for fold in 0..fold_edges.len() {
        let start = offsets[fold];
        let end = offsets[fold + 1];
        folds.push((
            accumulated.train_event[start..end].to_vec(),
            accumulated.train_total[start..end].to_vec(),
            accumulated.valid_event[start..end].to_vec(),
            accumulated.valid_total[start..end].to_vec(),
        ));
    }
    (folds, accumulated.full_event, accumulated.full_total)
}

fn fold_build(
    base_edges: &[f64],
    base_stats: Stats,
    candidate_bins: &[usize],
    has_missing: bool,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
) -> FoldBuild {
    let prebins = base_edges.len() + 1;
    let (base_event, base_total, base_valid_event, base_valid_total) = base_stats;
    let finite_event = &base_event[..prebins];
    let finite_total = &base_total[..prebins];

    let train_rows = base_total.iter().sum::<f64>();
    let minimum_count = (min_bin_fraction * train_rows).max(1.0);
    let partitions = candidate_partitions(
        base_edges,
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

    let mut candidates: Vec<usize> = candidate_bins
        .iter()
        .copied()
        .filter(|&value| value >= 2)
        .collect();
    candidates.sort_unstable();
    candidates.dedup();
    if candidates.is_empty() {
        return Err("candidate_bin_counts must contain at least one value >= 2".to_string());
    }

    let (fold_edges, final_base_edges, sample_rows, sample_unique) =
        sampled_quantile_edges(values, fold_ids, n_folds, prebin_count);
    let (fold_base_stats, full_base_event, full_base_total) = aggregate_all_prebins(
        values,
        y,
        fold_ids,
        &fold_edges,
        &final_base_edges,
        has_missing,
    );
    let final_prebins = final_base_edges.len() + 1;
    let n_missing = if has_missing {
        full_base_total
            .get(final_prebins)
            .copied()
            .unwrap_or(0.0) as usize
    } else {
        0
    };
    let finite_rows = values.len().saturating_sub(n_missing);
    let n_unique = if sample_unique == 0 {
        0
    } else if sample_unique == 1 {
        1
    } else if sample_rows > 0 && sample_unique * 100 >= sample_rows * 95 {
        finite_rows
    } else {
        sample_unique.min(finite_rows)
    };

    let folds: Vec<FoldBuild> = fold_edges
        .par_iter()
        .zip(fold_base_stats.into_par_iter())
        .map(|(edges, stats)| {
            fold_build(
                edges,
                stats,
                &candidates,
                has_missing,
                min_bin_fraction,
                min_events,
                min_nonevents,
            )
        })
        .collect();

    let mut best: Option<Best> = None;
    for &finite_bins in &candidates {
        for trend in [Trend::None, Trend::Increasing, Trend::Decreasing] {
            for &alpha in alphas {
                if alpha <= 0.0 {
                    continue;
                }
                let Some(score) = score_candidate(
                    &folds,
                    finite_bins,
                    trend,
                    alpha,
                    woe_clip,
                    mode_target,
                    values.len(),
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

    let best = match best {
        Some(best) => best,
        None if !relaxed && (min_bin_fraction > 0.0 || min_events > 0 || min_nonevents > 0) => {
            return fit_impl(
                values,
                y,
                fold_ids,
                &candidates,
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
            );
        }
        None => return Err("native optimal binning could not build a complete OOF candidate".to_string()),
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
    oof.par_iter_mut().enumerate().for_each(|(row, output)| {
        let fold = fold_ids[row] as usize;
        let (edges, map, finite_bins) = &fold_states[fold];
        let code = if values[row].is_finite() {
            bin_right(edges, values[row])
        } else if has_missing {
            *finite_bins
        } else {
            return;
        };
        *output = map[code];
    });

    let base_edges = final_base_edges;
    let full_minimum_count = (min_bin_fraction * values.len() as f64).max(1.0);
    let partitions = candidate_partitions(
        &base_edges,
        &full_base_event[..final_prebins],
        &full_base_total[..final_prebins],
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
                &full_base_event[..final_prebins],
                &full_base_total[..final_prebins],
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
    let (full_event, full_total) = collapse_stats(
        &full_base_event,
        &full_base_total,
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
