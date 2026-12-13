//! Native cross-fitted supervised encoders for already-discretized features.
//!
//! These kernels replace the NumPy sufficient-statistics loops used by
//! categorical features, legacy quantile bins, multiclass WOE, and regression
//! target-mean encoding. They intentionally operate on integer codes so the
//! category/bin construction policy remains independent from the estimator.

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

#[derive(Clone, Debug)]
pub struct BinaryEncodingResult {
    pub alpha: f64,
    pub full_encoding: Vec<f64>,
    pub unknown_encoding: f64,
    pub oof: Vec<f64>,
    pub loss: f64,
    pub baseline_loss: f64,
    pub quality: f64,
    pub information_value: f64,
}

#[derive(Clone, Debug)]
pub struct RegressionEncodingResult {
    pub alpha: f64,
    pub full_encoding: Vec<f64>,
    pub unknown_encoding: f64,
    pub oof: Vec<f64>,
    pub loss: f64,
    pub selection_loss: f64,
    pub baseline_loss: f64,
    pub quality: f64,
    pub raw_loss: f64,
}

#[derive(Clone, Debug)]
pub struct MulticlassEncodingResult {
    pub alpha: f64,
    pub full_encoding: Vec<f64>,
    pub oof: Vec<f64>,
    pub loss: f64,
    pub baseline_loss: f64,
    pub quality: f64,
    pub mutual_information: f64,
    pub n_classes: usize,
}

#[inline]
fn checked_code(code: i32, n_bins: usize) -> Result<usize, String> {
    if code < 0 {
        return Err("supervised encoding received a negative bin code".to_string());
    }
    let code = usize::try_from(code).map_err(|_| "bin code conversion failed".to_string())?;
    if code >= n_bins {
        return Err(format!("bin code {code} is outside n_bins={n_bins}"));
    }
    Ok(code)
}

fn validate_common(codes: &[i32], fold_ids: &[i32], n_bins: usize) -> Result<usize, String> {
    if codes.len() != fold_ids.len() {
        return Err("codes and fold_ids must have identical lengths".to_string());
    }
    if codes.is_empty() {
        return Err("supervised encoding requires at least one row".to_string());
    }
    if n_bins == 0 {
        return Err("n_bins must be positive".to_string());
    }
    let max_fold = fold_ids
        .iter()
        .copied()
        .max()
        .ok_or_else(|| "no fold identifiers are available".to_string())?;
    if max_fold < 1 {
        return Err("at least two folds are required".to_string());
    }
    for &fold in fold_ids {
        if fold < 0 {
            return Err("fold identifiers must be non-negative".to_string());
        }
    }
    Ok(max_fold as usize + 1)
}

pub fn fit_binary_codes(
    codes: &[i32],
    y: &[i8],
    fold_ids: &[i32],
    n_bins: usize,
    alphas: &[f64],
    woe_clip: f64,
    mode_target: bool,
) -> Result<BinaryEncodingResult, String> {
    if y.len() != codes.len() {
        return Err("codes and y must have identical lengths".to_string());
    }
    if alphas.is_empty() {
        return Err("at least one smoothing alpha is required".to_string());
    }
    let n_folds = validate_common(codes, fold_ids, n_bins)?;
    let mut fold_event = vec![0.0; n_folds * n_bins];
    let mut fold_total = vec![0.0; n_folds * n_bins];

    for index in 0..codes.len() {
        let code = checked_code(codes[index], n_bins)?;
        let fold = fold_ids[index] as usize;
        let offset = fold * n_bins + code;
        fold_total[offset] += 1.0;
        if y[index] != 0 {
            fold_event[offset] += 1.0;
        }
    }

    let mut full_event = vec![0.0; n_bins];
    let mut full_nonevent = vec![0.0; n_bins];
    let mut heldout_event = vec![0.0; n_folds];
    let mut heldout_nonevent = vec![0.0; n_folds];
    for fold in 0..n_folds {
        for bin in 0..n_bins {
            let offset = fold * n_bins + bin;
            let event = fold_event[offset];
            let nonevent = fold_total[offset] - event;
            full_event[bin] += event;
            full_nonevent[bin] += nonevent;
            heldout_event[fold] += event;
            heldout_nonevent[fold] += nonevent;
        }
    }

    let n_rows = codes.len() as f64;
    let eps = f64::EPSILON;
    let mut best: Option<(f64, Vec<f64>, Vec<f64>, f64, f64, f64, f64)> = None;
    // alpha, fold_maps, full_map, unknown, loss, baseline, IV

    for &alpha in alphas {
        if !alpha.is_finite() || alpha <= 0.0 {
            continue;
        }
        let mut fold_maps = vec![0.0; n_folds * n_bins];
        let mut loss = 0.0;
        let mut baseline_loss = 0.0;

        for fold in 0..n_folds {
            let total_event: f64 = full_event.iter().sum::<f64>() - heldout_event[fold];
            let total_nonevent: f64 =
                full_nonevent.iter().sum::<f64>() - heldout_nonevent[fold];
            let total_train = total_event + total_nonevent;
            let prior = ((total_event + alpha) / (total_train + 2.0 * alpha))
                .clamp(eps, 1.0 - eps);
            baseline_loss -= heldout_event[fold] * prior.ln()
                + heldout_nonevent[fold] * (1.0 - prior).ln();

            for bin in 0..n_bins {
                let offset = fold * n_bins + bin;
                let train_event = full_event[bin] - fold_event[offset];
                let heldout_total = fold_total[offset];
                let heldout_e = fold_event[offset];
                let heldout_ne = heldout_total - heldout_e;
                let train_nonevent =
                    full_nonevent[bin] - (fold_total[offset] - fold_event[offset]);
                let train_total = train_event + train_nonevent;

                let (map, probability) = if mode_target {
                    let map = (train_event + alpha * prior) / (train_total + alpha);
                    (map, map.clamp(eps, 1.0 - eps))
                } else {
                    let event_share =
                        (train_event + alpha) / (total_event + alpha * n_bins as f64);
                    let nonevent_share =
                        (train_nonevent + alpha) / (total_nonevent + alpha * n_bins as f64);
                    let raw_map = (event_share / nonevent_share.max(eps))
                        .ln()
                        .clamp(-woe_clip, woe_clip);
                    let map = if train_total > 0.0 { raw_map } else { 0.0 };
                    let logit_prior = (prior / (1.0 - prior)).ln();
                    let probability =
                        (1.0 / (1.0 + (-(logit_prior + map).clamp(-35.0, 35.0)).exp()))
                            .clamp(eps, 1.0 - eps);
                    (map, probability)
                };
                fold_maps[offset] = map;
                loss -= heldout_e * probability.ln()
                    + heldout_ne * (1.0 - probability).ln();
            }
        }

        loss /= n_rows;
        baseline_loss /= n_rows;

        let total_event: f64 = full_event.iter().sum();
        let total_nonevent: f64 = full_nonevent.iter().sum();
        let total_full = total_event + total_nonevent;
        let global_prior =
            ((total_event + alpha) / (total_full + 2.0 * alpha)).clamp(eps, 1.0 - eps);
        let mut full_map = vec![0.0; n_bins];
        let mut information_value = 0.0;
        let unknown;

        if mode_target {
            for bin in 0..n_bins {
                let total = full_event[bin] + full_nonevent[bin];
                full_map[bin] =
                    (full_event[bin] + alpha * global_prior) / (total + alpha);
            }
            unknown = global_prior;
        } else {
            for bin in 0..n_bins {
                let event_share =
                    (full_event[bin] + alpha) / (total_event + alpha * n_bins as f64);
                let nonevent_share =
                    (full_nonevent[bin] + alpha) / (total_nonevent + alpha * n_bins as f64);
                let map = (event_share / nonevent_share.max(eps))
                    .ln()
                    .clamp(-woe_clip, woe_clip);
                full_map[bin] = map;
                information_value += (event_share - nonevent_share) * map;
            }
            unknown = 0.0;
        }

        if best
            .as_ref()
            .is_none_or(|(_, _, _, _, best_loss, _, _)| loss < *best_loss)
        {
            best = Some((
                alpha,
                fold_maps,
                full_map,
                unknown,
                loss,
                baseline_loss,
                information_value.max(0.0),
            ));
        }
    }

    let (alpha, fold_maps, full_encoding, unknown_encoding, loss, baseline_loss, information_value) =
        best.ok_or_else(|| "no valid smoothing alpha was provided".to_string())?;
    let quality = (1.0 - loss / baseline_loss.max(eps)).max(0.0);
    let mut oof = vec![0.0; codes.len()];
    for index in 0..codes.len() {
        let code = checked_code(codes[index], n_bins)?;
        let fold = fold_ids[index] as usize;
        oof[index] = fold_maps[fold * n_bins + code];
    }

    Ok(BinaryEncodingResult {
        alpha,
        full_encoding,
        unknown_encoding,
        oof,
        loss,
        baseline_loss,
        quality,
        information_value,
    })
}

pub fn fit_regression_codes(
    codes: &[i32],
    y: &[f64],
    fold_ids: &[i32],
    n_bins: usize,
    alphas: &[f64],
) -> Result<RegressionEncodingResult, String> {
    if y.len() != codes.len() {
        return Err("codes and y must have identical lengths".to_string());
    }
    if y.iter().any(|value| !value.is_finite()) {
        return Err("regression target must be finite".to_string());
    }
    let n_folds = validate_common(codes, fold_ids, n_bins)?;
    let mut fold_count = vec![0.0; n_folds * n_bins];
    let mut fold_sum = vec![0.0; n_folds * n_bins];
    let mut fold_sumsq = vec![0.0; n_folds * n_bins];

    for index in 0..codes.len() {
        let code = checked_code(codes[index], n_bins)?;
        let fold = fold_ids[index] as usize;
        let offset = fold * n_bins + code;
        let value = y[index];
        fold_count[offset] += 1.0;
        fold_sum[offset] += value;
        fold_sumsq[offset] += value * value;
    }

    let mut full_count = vec![0.0; n_bins];
    let mut full_sum = vec![0.0; n_bins];
    for fold in 0..n_folds {
        for bin in 0..n_bins {
            let offset = fold * n_bins + bin;
            full_count[bin] += fold_count[offset];
            full_sum[bin] += fold_sum[offset];
        }
    }
    let global_mean = y.iter().sum::<f64>() / y.len() as f64;
    let n_rows = y.len() as f64;
    let eps = f64::EPSILON;
    let mut best: Option<(f64, Vec<f64>, Vec<f64>, f64, f64)> = None;
    // alpha, maps, full_map, mse, baseline_mse

    for &alpha in alphas {
        if !alpha.is_finite() || alpha <= 0.0 {
            continue;
        }
        let mut maps = vec![0.0; n_folds * n_bins];
        let mut sse = 0.0;
        let mut baseline_sse = 0.0;

        for fold in 0..n_folds {
            let mut train_count_total: f64 = 0.0;
            let mut train_sum_total: f64 = 0.0;
            for bin in 0..n_bins {
                let offset = fold * n_bins + bin;
                train_count_total += full_count[bin] - fold_count[offset];
                train_sum_total += full_sum[bin] - fold_sum[offset];
            }
            let prior = train_sum_total / train_count_total.max(1.0);

            for bin in 0..n_bins {
                let offset = fold * n_bins + bin;
                let train_count = full_count[bin] - fold_count[offset];
                let train_sum = full_sum[bin] - fold_sum[offset];
                let map = (train_sum + alpha * prior) / (train_count + alpha);
                maps[offset] = map;
                sse += fold_sumsq[offset]
                    - 2.0 * map * fold_sum[offset]
                    + map * map * fold_count[offset];

                baseline_sse += fold_sumsq[offset]
                    - 2.0 * prior * fold_sum[offset]
                    + prior * prior * fold_count[offset];
            }
        }

        let mse = sse / n_rows;
        let baseline_mse = baseline_sse / n_rows;
        let selection_loss = mse / baseline_mse.max(eps);
        let mut full_map = vec![0.0; n_bins];
        for bin in 0..n_bins {
            full_map[bin] =
                (full_sum[bin] + alpha * global_mean) / (full_count[bin] + alpha);
        }

        if best.as_ref().is_none_or(|(_, _, _, best_mse, best_baseline)| {
            selection_loss < *best_mse / best_baseline.max(eps)
        }) {
            best = Some((alpha, maps, full_map, mse, baseline_mse));
        }
    }

    let (alpha, maps, full_encoding, loss, baseline_loss) =
        best.ok_or_else(|| "no valid smoothing alpha was provided".to_string())?;
    let selection_loss = loss / baseline_loss.max(eps);
    let quality = (1.0 - selection_loss).max(0.0);
    let mut oof = vec![0.0; codes.len()];
    for index in 0..codes.len() {
        let code = checked_code(codes[index], n_bins)?;
        let fold = fold_ids[index] as usize;
        oof[index] = maps[fold * n_bins + code];
    }

    Ok(RegressionEncodingResult {
        alpha,
        full_encoding,
        unknown_encoding: global_mean,
        oof,
        loss,
        selection_loss,
        baseline_loss,
        quality,
        raw_loss: loss,
    })
}

pub fn fit_multiclass_codes(
    codes: &[i32],
    y: &[i32],
    fold_ids: &[i32],
    n_bins: usize,
    n_classes: usize,
    alphas: &[f64],
    woe_clip: f64,
) -> Result<MulticlassEncodingResult, String> {
    if y.len() != codes.len() {
        return Err("codes and y must have identical lengths".to_string());
    }
    if n_classes < 2 {
        return Err("multiclass encoding requires at least two classes".to_string());
    }
    let n_folds = validate_common(codes, fold_ids, n_bins)?;
    let width = n_bins * n_classes;
    let mut fold_counts = vec![0.0; n_folds * width];

    for index in 0..codes.len() {
        let code = checked_code(codes[index], n_bins)?;
        let class = usize::try_from(y[index])
            .map_err(|_| "class code must be non-negative".to_string())?;
        if class >= n_classes {
            return Err(format!("class code {class} is outside n_classes={n_classes}"));
        }
        let fold = fold_ids[index] as usize;
        fold_counts[fold * width + code * n_classes + class] += 1.0;
    }

    let mut full_counts = vec![0.0; width];
    let mut full_class = vec![0.0; n_classes];
    for fold in 0..n_folds {
        for bin in 0..n_bins {
            for class in 0..n_classes {
                let source = fold * width + bin * n_classes + class;
                let target = bin * n_classes + class;
                full_counts[target] += fold_counts[source];
                full_class[class] += fold_counts[source];
            }
        }
    }
    // full_class was accumulated once per fold from disjoint fold counts, so it
    // is already the true class total.
    let full_total: f64 = full_class.iter().sum();
    let n_rows = codes.len() as f64;
    let eps = f64::EPSILON;
    let mut best: Option<(f64, Vec<f64>, Vec<f64>, f64, f64, f64)> = None;
    // alpha, maps, full_map, loss, baseline, MI

    for &alpha in alphas {
        if !alpha.is_finite() || alpha <= 0.0 {
            continue;
        }
        let mut maps = vec![0.0; n_folds * width];
        let mut loss = 0.0;
        let mut baseline_loss = 0.0;

        for fold in 0..n_folds {
            let mut train_class = vec![0.0; n_classes];
            let mut heldout_class = vec![0.0; n_classes];
            for class in 0..n_classes {
                for bin in 0..n_bins {
                    heldout_class[class] +=
                        fold_counts[fold * width + bin * n_classes + class];
                }
                train_class[class] = full_class[class] - heldout_class[class];
            }
            let train_total: f64 = train_class.iter().sum();
            let priors: Vec<f64> = train_class
                .iter()
                .map(|&count| {
                    ((count + alpha) / (train_total + alpha * n_classes as f64))
                        .clamp(eps, 1.0)
                })
                .collect();
            for class in 0..n_classes {
                baseline_loss -= heldout_class[class] * priors[class].ln();
            }

            for bin in 0..n_bins {
                let mut train_bin_total = 0.0;
                for class in 0..n_classes {
                    let source = fold * width + bin * n_classes + class;
                    train_bin_total += full_counts[bin * n_classes + class] - fold_counts[source];
                }

                let mut logits = vec![0.0; n_classes];
                for class in 0..n_classes {
                    let source = fold * width + bin * n_classes + class;
                    let train_count =
                        full_counts[bin * n_classes + class] - fold_counts[source];
                    let train_rest = train_bin_total - train_count;
                    let class_rest = train_total - train_class[class];
                    let event_share =
                        (train_count + alpha) / (train_class[class] + alpha * n_bins as f64);
                    let rest_share =
                        (train_rest + alpha) / (class_rest + alpha * n_bins as f64);
                    let raw_map = (event_share / rest_share.max(eps))
                        .ln()
                        .clamp(-woe_clip, woe_clip);
                    let map = if train_bin_total > 0.0 { raw_map } else { 0.0 };
                    maps[fold * width + bin * n_classes + class] = map;
                    logits[class] = priors[class].ln() + map;
                }
                let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut normalizer = 0.0;
                for logit in &mut logits {
                    *logit = (*logit - max_logit).exp();
                    normalizer += *logit;
                }
                for class in 0..n_classes {
                    let probability = (logits[class] / normalizer.max(eps)).clamp(eps, 1.0);
                    let heldout =
                        fold_counts[fold * width + bin * n_classes + class];
                    loss -= heldout * probability.ln();
                }
            }
        }
        loss /= n_rows;
        baseline_loss /= n_rows;

        let mut full_map = vec![0.0; width];
        for bin in 0..n_bins {
            let bin_total: f64 = (0..n_classes)
                .map(|class| full_counts[bin * n_classes + class])
                .sum();
            for class in 0..n_classes {
                let count = full_counts[bin * n_classes + class];
                let rest = bin_total - count;
                let class_rest = full_total - full_class[class];
                let event_share =
                    (count + alpha) / (full_class[class] + alpha * n_bins as f64);
                let rest_share =
                    (rest + alpha) / (class_rest + alpha * n_bins as f64);
                full_map[bin * n_classes + class] =
                    (event_share / rest_share.max(eps)).ln().clamp(-woe_clip, woe_clip);
            }
        }

        let mut mutual_information = 0.0;
        for bin in 0..n_bins {
            let bin_count: f64 = (0..n_classes)
                .map(|class| full_counts[bin * n_classes + class])
                .sum();
            if bin_count <= 0.0 {
                continue;
            }
            for class in 0..n_classes {
                let count = full_counts[bin * n_classes + class];
                if count <= 0.0 {
                    continue;
                }
                let joint = count / full_total.max(1.0);
                let expected =
                    (bin_count / full_total.max(1.0)) * (full_class[class] / full_total.max(1.0));
                mutual_information += joint * (joint / expected.max(eps)).ln();
            }
        }

        if best
            .as_ref()
            .is_none_or(|(_, _, _, best_loss, _, _)| loss < *best_loss)
        {
            best = Some((
                alpha,
                maps,
                full_map,
                loss,
                baseline_loss,
                mutual_information.max(0.0),
            ));
        }
    }

    let (alpha, maps, full_encoding, loss, baseline_loss, mutual_information) =
        best.ok_or_else(|| "no valid smoothing alpha was provided".to_string())?;
    let quality = (1.0 - loss / baseline_loss.max(eps)).max(0.0);
    let mut oof = vec![0.0; codes.len() * n_classes];
    for index in 0..codes.len() {
        let code = checked_code(codes[index], n_bins)?;
        let fold = fold_ids[index] as usize;
        let source = fold * width + code * n_classes;
        let target = index * n_classes;
        oof[target..target + n_classes]
            .copy_from_slice(&maps[source..source + n_classes]);
    }

    Ok(MulticlassEncodingResult {
        alpha,
        full_encoding,
        oof,
        loss,
        baseline_loss,
        quality,
        mutual_information,
        n_classes,
    })
}

#[cfg(test)]
mod tests {
    use super::{fit_binary_codes, fit_multiclass_codes, fit_regression_codes};

    #[test]
    fn binary_codes_produce_finite_oof_and_positive_quality() {
        let codes: Vec<i32> = (0..400).map(|i| i % 4).collect();
        let y: Vec<i8> = codes.iter().map(|&code| (code >= 2) as i8).collect();
        let folds: Vec<i32> = (0..400).map(|i| i % 5).collect();
        let result =
            fit_binary_codes(&codes, &y, &folds, 4, &[0.5, 1.0], 8.0, false).unwrap();
        assert_eq!(result.oof.len(), codes.len());
        assert!(result.loss.is_finite());
        assert!(result.quality > 0.0);
        assert!(result.information_value > 0.0);
    }

    #[test]
    fn regression_codes_are_finite() {
        let codes: Vec<i32> = (0..200).map(|i| i % 4).collect();
        let y: Vec<f64> = codes.iter().map(|&code| code as f64 + 0.1).collect();
        let folds: Vec<i32> = (0..200).map(|i| i % 5).collect();
        let result = fit_regression_codes(&codes, &y, &folds, 4, &[1.0, 5.0]).unwrap();
        assert_eq!(result.oof.len(), codes.len());
        assert!(result.quality > 0.0);
    }

    #[test]
    fn multiclass_codes_return_row_by_class_oof() {
        let codes: Vec<i32> = (0..300).map(|i| i % 6).collect();
        let y: Vec<i32> = codes.iter().map(|&code| code / 2).collect();
        let folds: Vec<i32> = (0..300).map(|i| i % 5).collect();
        let result =
            fit_multiclass_codes(&codes, &y, &folds, 6, 3, &[0.5, 1.0], 8.0).unwrap();
        assert_eq!(result.oof.len(), codes.len() * 3);
        assert_eq!(result.n_classes, 3);
        assert!(result.loss.is_finite());
    }
}
