//! Native cross-fitted encoders for already-binned/categorical integer codes.
//!
//! This module removes the remaining NumPy bincount / fold-map hot path from
//! supervised preprocessing. Python keeps orchestration and a correctness
//! fallback; production wheels execute these kernels in Rust.

#[derive(Clone, Debug)]
type BinaryBest = (f64, f64, f64, f64, Vec<f64>, Vec<f64>, Vec<f64>, f64);
type MulticlassBest = (f64, f64, f64, f64, Vec<f64>, Vec<f64>, f64);
type RegressionBest = (f64, f64, f64, f64, Vec<f64>, Vec<f64>);

pub struct EncodingOutput {
    pub full: Vec<f64>,
    pub full_rows: usize,
    pub full_cols: usize,
    pub unknown: Vec<f64>,
    pub oof: Vec<f64>,
    pub oof_cols: usize,
    pub alpha: f64,
    pub loss: f64,
    pub selection_loss: f64,
    pub baseline_loss: f64,
    pub quality: f64,
    pub information_value: Option<f64>,
    pub mutual_information: Option<f64>,
    pub raw_loss: Option<f64>,
}

fn validate_codes(codes: &[i32], n_bins: usize, folds: &[i32]) -> Result<usize, String> {
    if codes.len() != folds.len() {
        return Err("codes and fold_ids must have identical lengths".to_string());
    }
    if n_bins == 0 {
        return Err("n_bins must be positive".to_string());
    }
    if codes
        .iter()
        .any(|&code| code < 0 || code as usize >= n_bins)
    {
        return Err("codes contain an out-of-range bin".to_string());
    }
    let max_fold = *folds
        .iter()
        .max()
        .ok_or_else(|| "fold_ids cannot be empty".to_string())?;
    if max_fold < 1 || folds.iter().any(|&fold| fold < 0) {
        return Err("fold_ids must contain at least two non-negative folds".to_string());
    }
    Ok(max_fold as usize + 1)
}

#[inline]
fn logit(value: f64) -> f64 {
    let eps = f64::EPSILON;
    let clipped = value.clamp(eps, 1.0 - eps);
    (clipped / (1.0 - clipped)).ln()
}

fn materialize_rows_1d(
    maps: &[f64],
    n_bins: usize,
    fold_ids: &[i32],
    codes: &[i32],
    rows: Option<&[usize]>,
) -> Vec<f64> {
    match rows {
        Some(rows) => rows
            .iter()
            .map(|&row| maps[fold_ids[row] as usize * n_bins + codes[row] as usize])
            .collect(),
        None => (0..codes.len())
            .map(|row| maps[fold_ids[row] as usize * n_bins + codes[row] as usize])
            .collect(),
    }
}

fn materialize_rows_multi(
    maps: &[f64],
    n_bins: usize,
    n_classes: usize,
    fold_ids: &[i32],
    codes: &[i32],
    rows: Option<&[usize]>,
) -> Vec<f64> {
    let selected: Vec<usize> = match rows {
        Some(rows) => rows.to_vec(),
        None => (0..codes.len()).collect(),
    };
    let mut out = Vec::with_capacity(selected.len() * n_classes);
    for row in selected {
        let base = (fold_ids[row] as usize * n_bins + codes[row] as usize) * n_classes;
        out.extend_from_slice(&maps[base..base + n_classes]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn encode_binary(
    codes: &[i32],
    n_bins: usize,
    y: &[i8],
    fold_ids: &[i32],
    alphas: &[f64],
    woe_clip: f64,
    target_mode: bool,
    rows: Option<&[usize]>,
) -> Result<EncodingOutput, String> {
    if codes.len() != y.len() {
        return Err("codes and y must have identical lengths".to_string());
    }
    if y.iter().any(|&value| value != 0 && value != 1) {
        return Err("binary encoder requires y encoded as 0/1".to_string());
    }
    let n_folds = validate_codes(codes, n_bins, fold_ids)?;
    let cells = n_folds * n_bins;
    let mut fold_event = vec![0.0; cells];
    let mut fold_total = vec![0.0; cells];

    for row in 0..codes.len() {
        let index = fold_ids[row] as usize * n_bins + codes[row] as usize;
        fold_total[index] += 1.0;
        fold_event[index] += f64::from(y[row]);
    }

    let mut full_event = vec![0.0; n_bins];
    let mut full_total = vec![0.0; n_bins];
    for fold in 0..n_folds {
        for bin in 0..n_bins {
            let idx = fold * n_bins + bin;
            full_event[bin] += fold_event[idx];
            full_total[bin] += fold_total[idx];
        }
    }
    let full_nonevent: Vec<f64> = full_total
        .iter()
        .zip(&full_event)
        .map(|(&total, &event)| total - event)
        .collect();
    let n_rows = codes.len().max(1) as f64;
    let eps = f64::EPSILON;

    let mut best: Option<BinaryBest> = None;
    for &alpha in alphas {
        if alpha <= 0.0 {
            continue;
        }
        let mut maps = vec![0.0; cells];
        let mut loss = 0.0;
        let mut baseline_loss = 0.0;

        for fold in 0..n_folds {
            let mut total_event = 0.0;
            let mut total_nonevent = 0.0;
            let mut heldout_event = 0.0;
            let mut heldout_nonevent = 0.0;
            for bin in 0..n_bins {
                let idx = fold * n_bins + bin;
                total_event += full_event[bin] - fold_event[idx];
                total_nonevent +=
                    full_nonevent[bin] - (fold_total[idx] - fold_event[idx]);
                heldout_event += fold_event[idx];
                heldout_nonevent += fold_total[idx] - fold_event[idx];
            }
            let prior = ((total_event + alpha)
                / (total_event + total_nonevent + 2.0 * alpha))
                .clamp(eps, 1.0 - eps);
            baseline_loss -= heldout_event * prior.ln()
                + heldout_nonevent * (1.0 - prior).ln();
            let prior_logit = logit(prior);

            for bin in 0..n_bins {
                let idx = fold * n_bins + bin;
                let train_event = full_event[bin] - fold_event[idx];
                let train_total = full_total[bin] - fold_total[idx];
                let train_nonevent = train_total - train_event;
                let (value, probability) = if target_mode {
                    let value =
                        (train_event + alpha * prior) / (train_total + alpha);
                    (value, value.clamp(eps, 1.0 - eps))
                } else {
                    let pe = (train_event + alpha)
                        / (total_event + alpha * n_bins as f64);
                    let pn = (train_nonevent + alpha)
                        / (total_nonevent + alpha * n_bins as f64);
                    let value = if train_total > 0.0 {
                        (pe / pn).ln().clamp(-woe_clip, woe_clip)
                    } else {
                        0.0
                    };
                    let probability = (1.0
                        / (1.0 + (-(prior_logit + value).clamp(-35.0, 35.0)).exp()))
                    .clamp(eps, 1.0 - eps);
                    (value, probability)
                };
                maps[idx] = value;
                let heldout_e = fold_event[idx];
                let heldout_n = fold_total[idx] - heldout_e;
                loss -= heldout_e * probability.ln()
                    + heldout_n * (1.0 - probability).ln();
            }
        }

        loss /= n_rows;
        baseline_loss /= n_rows;
        let quality = (1.0 - loss / baseline_loss.max(eps)).max(0.0);

        let total_event: f64 = full_event.iter().sum();
        let total_nonevent: f64 = full_nonevent.iter().sum();
        let global_prior =
            (total_event + alpha) / (total_event + total_nonevent + 2.0 * alpha);
        let mut full_map = vec![0.0; n_bins];
        let mut information_value = 0.0;
        if target_mode {
            for bin in 0..n_bins {
                full_map[bin] =
                    (full_event[bin] + alpha * global_prior) / (full_total[bin] + alpha);
            }
        } else {
            for bin in 0..n_bins {
                let pe = (full_event[bin] + alpha)
                    / (total_event + alpha * n_bins as f64);
                let pn = (full_nonevent[bin] + alpha)
                    / (total_nonevent + alpha * n_bins as f64);
                let woe = (pe / pn).ln().clamp(-woe_clip, woe_clip);
                full_map[bin] = if full_total[bin] > 0.0 { woe } else { 0.0 };
                information_value += (pe - pn) * woe;
            }
        }
        let unknown = if target_mode {
            vec![global_prior]
        } else {
            vec![0.0]
        };

        if best
            .as_ref()
            .is_none_or(|current| loss < current.0)
        {
            best = Some((
                loss,
                baseline_loss,
                quality,
                alpha,
                maps,
                full_map,
                unknown,
                information_value.max(0.0),
            ));
        }
    }

    let (loss, baseline_loss, quality, alpha, maps, full, unknown, iv) =
        best.ok_or_else(|| "no positive smoothing candidate supplied".to_string())?;
    let oof = materialize_rows_1d(&maps, n_bins, fold_ids, codes, rows);
    Ok(EncodingOutput {
        full,
        full_rows: n_bins,
        full_cols: 1,
        unknown,
        oof,
        oof_cols: 1,
        alpha,
        loss,
        selection_loss: loss,
        baseline_loss,
        quality,
        information_value: Some(iv),
        mutual_information: None,
        raw_loss: None,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn encode_multiclass(
    codes: &[i32],
    n_bins: usize,
    y: &[i32],
    fold_ids: &[i32],
    n_classes: usize,
    alphas: &[f64],
    woe_clip: f64,
    rows: Option<&[usize]>,
) -> Result<EncodingOutput, String> {
    if codes.len() != y.len() {
        return Err("codes and y must have identical lengths".to_string());
    }
    if n_classes < 2 || y.iter().any(|&value| value < 0 || value as usize >= n_classes) {
        return Err("multiclass y contains an out-of-range class".to_string());
    }
    let n_folds = validate_codes(codes, n_bins, fold_ids)?;
    let cells = n_folds * n_bins * n_classes;
    let mut fold_counts = vec![0.0; cells];

    for row in 0..codes.len() {
        let idx = (fold_ids[row] as usize * n_bins + codes[row] as usize) * n_classes
            + y[row] as usize;
        fold_counts[idx] += 1.0;
    }

    let mut full_counts = vec![0.0; n_bins * n_classes];
    for fold in 0..n_folds {
        for bin in 0..n_bins {
            for class in 0..n_classes {
                full_counts[bin * n_classes + class] +=
                    fold_counts[(fold * n_bins + bin) * n_classes + class];
            }
        }
    }
    let mut full_class = vec![0.0; n_classes];
    for bin in 0..n_bins {
        for class in 0..n_classes {
            full_class[class] += full_counts[bin * n_classes + class];
        }
    }
    let full_total: f64 = full_class.iter().sum();
    let n_rows = codes.len().max(1) as f64;
    let eps = f64::EPSILON;

    let mut best: Option<MulticlassBest> = None;
    for &alpha in alphas {
        if alpha <= 0.0 {
            continue;
        }
        let mut maps = vec![0.0; cells];
        let mut loss = 0.0;
        let mut baseline_loss = 0.0;

        for fold in 0..n_folds {
            let mut train_class = vec![0.0; n_classes];
            let mut heldout_class = vec![0.0; n_classes];
            for bin in 0..n_bins {
                for class in 0..n_classes {
                    let fidx = (fold * n_bins + bin) * n_classes + class;
                    let count = fold_counts[fidx];
                    train_class[class] += full_counts[bin * n_classes + class] - count;
                    heldout_class[class] += count;
                }
            }
            let train_total: f64 = train_class.iter().sum();
            let mut priors = vec![0.0; n_classes];
            for class in 0..n_classes {
                priors[class] = ((train_class[class] + alpha)
                    / (train_total + alpha * n_classes as f64))
                    .clamp(eps, 1.0);
                baseline_loss -= heldout_class[class] * priors[class].ln();
            }

            for bin in 0..n_bins {
                let mut train_bin_total = 0.0;
                for class in 0..n_classes {
                    let fidx = (fold * n_bins + bin) * n_classes + class;
                    train_bin_total +=
                        full_counts[bin * n_classes + class] - fold_counts[fidx];
                }
                let mut logits = vec![0.0; n_classes];
                for class in 0..n_classes {
                    let fidx = (fold * n_bins + bin) * n_classes + class;
                    let train_count =
                        full_counts[bin * n_classes + class] - fold_counts[fidx];
                    let rest_count = train_bin_total - train_count;
                    let class_rest = train_total - train_class[class];
                    let pe = (train_count + alpha)
                        / (train_class[class] + alpha * n_bins as f64);
                    let pr = (rest_count + alpha)
                        / (class_rest + alpha * n_bins as f64);
                    let woe = if train_bin_total > 0.0 {
                        (pe / pr).ln().clamp(-woe_clip, woe_clip)
                    } else {
                        0.0
                    };
                    maps[fidx] = woe;
                    logits[class] = priors[class].ln() + woe;
                }
                let max_logit = logits
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut denom = 0.0;
                for value in &mut logits {
                    *value = (*value - max_logit).exp();
                    denom += *value;
                }
                for class in 0..n_classes {
                    let probability = (logits[class] / denom).clamp(eps, 1.0);
                    let heldout =
                        fold_counts[(fold * n_bins + bin) * n_classes + class];
                    loss -= heldout * probability.ln();
                }
            }
        }

        loss /= n_rows;
        baseline_loss /= n_rows;
        let quality = (1.0 - loss / baseline_loss.max(eps)).max(0.0);

        let mut full_map = vec![0.0; n_bins * n_classes];
        for bin in 0..n_bins {
            let bin_total: f64 = (0..n_classes)
                .map(|class| full_counts[bin * n_classes + class])
                .sum();
            for class in 0..n_classes {
                let count = full_counts[bin * n_classes + class];
                let rest = bin_total - count;
                let class_rest = full_total - full_class[class];
                let pe = (count + alpha) / (full_class[class] + alpha * n_bins as f64);
                let pr = (rest + alpha) / (class_rest + alpha * n_bins as f64);
                full_map[bin * n_classes + class] = if bin_total > 0.0 {
                    (pe / pr).ln().clamp(-woe_clip, woe_clip)
                } else {
                    0.0
                };
            }
        }

        let mut mi = 0.0;
        for bin in 0..n_bins {
            let bin_total: f64 = (0..n_classes)
                .map(|class| full_counts[bin * n_classes + class])
                .sum();
            for class in 0..n_classes {
                let count = full_counts[bin * n_classes + class];
                if count <= 0.0 || full_total <= 0.0 {
                    continue;
                }
                let joint = count / full_total;
                let p_bin = bin_total / full_total;
                let p_class = full_class[class] / full_total;
                let expected = p_bin * p_class;
                if expected > 0.0 {
                    mi += joint * (joint / expected).ln();
                }
            }
        }

        if best
            .as_ref()
            .is_none_or(|current| loss < current.0)
        {
            best = Some((
                loss,
                baseline_loss,
                quality,
                alpha,
                maps,
                full_map,
                mi.max(0.0),
            ));
        }
    }

    let (loss, baseline_loss, quality, alpha, maps, full, mi) =
        best.ok_or_else(|| "no positive smoothing candidate supplied".to_string())?;
    let oof = materialize_rows_multi(
        &maps,
        n_bins,
        n_classes,
        fold_ids,
        codes,
        rows,
    );
    Ok(EncodingOutput {
        full,
        full_rows: n_bins,
        full_cols: n_classes,
        unknown: vec![0.0; n_classes],
        oof,
        oof_cols: n_classes,
        alpha,
        loss,
        selection_loss: loss,
        baseline_loss,
        quality,
        information_value: None,
        mutual_information: Some(mi),
        raw_loss: None,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn encode_regression(
    codes: &[i32],
    n_bins: usize,
    y: &[f64],
    fold_ids: &[i32],
    alphas: &[f64],
    rows: Option<&[usize]>,
) -> Result<EncodingOutput, String> {
    if codes.len() != y.len() {
        return Err("codes and y must have identical lengths".to_string());
    }
    if y.iter().any(|value| !value.is_finite()) {
        return Err("regression y must be finite".to_string());
    }
    let n_folds = validate_codes(codes, n_bins, fold_ids)?;
    let cells = n_folds * n_bins;
    let mut fold_count = vec![0.0; cells];
    let mut fold_sum = vec![0.0; cells];
    let mut fold_sumsq = vec![0.0; cells];

    for row in 0..codes.len() {
        let idx = fold_ids[row] as usize * n_bins + codes[row] as usize;
        fold_count[idx] += 1.0;
        fold_sum[idx] += y[row];
        fold_sumsq[idx] += y[row] * y[row];
    }
    let mut full_count = vec![0.0; n_bins];
    let mut full_sum = vec![0.0; n_bins];
    for fold in 0..n_folds {
        for bin in 0..n_bins {
            let idx = fold * n_bins + bin;
            full_count[bin] += fold_count[idx];
            full_sum[bin] += fold_sum[idx];
        }
    }
    let global_mean = y.iter().sum::<f64>() / y.len().max(1) as f64;
    let n_rows = y.len().max(1) as f64;
    let eps = f64::EPSILON;
    let mut best: Option<RegressionBest> = None;

    for &alpha in alphas {
        if alpha <= 0.0 {
            continue;
        }
        let mut maps = vec![0.0; cells];
        let mut sse = 0.0;
        let mut baseline_sse = 0.0;

        for fold in 0..n_folds {
            let mut train_count: f64 = 0.0;
            let mut train_sum: f64 = 0.0;
            let mut heldout_count: f64 = 0.0;
            let mut heldout_sum: f64 = 0.0;
            let mut heldout_sumsq: f64 = 0.0;
            for bin in 0..n_bins {
                let idx = fold * n_bins + bin;
                train_count += full_count[bin] - fold_count[idx];
                train_sum += full_sum[bin] - fold_sum[idx];
                heldout_count += fold_count[idx];
                heldout_sum += fold_sum[idx];
                heldout_sumsq += fold_sumsq[idx];
            }
            let prior = train_sum / train_count.max(1.0);
            baseline_sse += heldout_sumsq
                - 2.0 * prior * heldout_sum
                + prior * prior * heldout_count;

            for bin in 0..n_bins {
                let idx = fold * n_bins + bin;
                let count = full_count[bin] - fold_count[idx];
                let sum = full_sum[bin] - fold_sum[idx];
                let map = (sum + alpha * prior) / (count + alpha);
                maps[idx] = map;
                sse += fold_sumsq[idx]
                    - 2.0 * map * fold_sum[idx]
                    + map * map * fold_count[idx];
            }
        }

        let mse = sse / n_rows;
        let baseline_mse = baseline_sse / n_rows;
        let relative = mse / baseline_mse.max(eps);
        let full_map: Vec<f64> = (0..n_bins)
            .map(|bin| {
                (full_sum[bin] + alpha * global_mean) / (full_count[bin] + alpha)
            })
            .collect();

        if best
            .as_ref()
            .is_none_or(|current| relative < current.2)
        {
            best = Some((mse, baseline_mse, relative, alpha, maps, full_map));
        }
    }

    let (mse, baseline_mse, relative, alpha, maps, full) =
        best.ok_or_else(|| "no positive smoothing candidate supplied".to_string())?;
    let oof = materialize_rows_1d(&maps, n_bins, fold_ids, codes, rows);
    Ok(EncodingOutput {
        full,
        full_rows: n_bins,
        full_cols: 1,
        unknown: vec![global_mean],
        oof,
        oof_cols: 1,
        alpha,
        loss: mse,
        selection_loss: relative,
        baseline_loss: baseline_mse,
        quality: (1.0 - relative).max(0.0),
        information_value: None,
        mutual_information: None,
        raw_loss: Some(mse),
    })
}
