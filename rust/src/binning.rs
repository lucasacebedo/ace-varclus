//! Quantile bin assignment matching `np.quantile(..., method="linear")` and
//! right-sided `np.searchsorted`.

use rayon::prelude::*;

#[derive(Clone, Debug, PartialEq)]
pub struct NumericBins {
    pub codes: Vec<i32>,
    pub edges: Vec<f64>,
    pub n_bins: usize,
    pub missing_bin: isize,
}

pub fn numeric_bins(values: &[f64], sample: Option<&[f64]>, requested_bins: usize) -> NumericBins {
    if let Some(sample) = sample {
        return assign_from_sample(values, sample, requested_bins);
    }

    let mut finite = Vec::new();
    let mut any_missing = false;
    let mut min_value = f64::INFINITY;
    let mut max_value = f64::NEG_INFINITY;
    for &value in values {
        if value.is_finite() {
            finite.push(value);
            min_value = min_value.min(value);
            max_value = max_value.max(value);
        } else {
            any_missing = true;
        }
    }

    if finite.is_empty() {
        return NumericBins {
            codes: vec![0; values.len()],
            edges: Vec::new(),
            n_bins: 1,
            missing_bin: 0,
        };
    }
    if requested_bins <= 1 || min_value == max_value {
        return paint_missing(values, constant_bins(values.len(), any_missing));
    }
    assign_from_sample(values, &finite, requested_bins)
}


pub fn assign_edges(values: &[f64], edges: &[f64], missing_bin: isize) -> Vec<i32> {
    let mut codes = vec![0; values.len()];
    let missing = if missing_bin < 0 {
        -1
    } else {
        i32::try_from(missing_bin).unwrap_or(i32::MAX)
    };
    paint_codes(values, edges, missing, &mut codes);
    codes
}

fn constant_bins(n_values: usize, any_missing: bool) -> NumericBins {
    if any_missing {
        NumericBins {
            codes: vec![0; n_values],
            edges: Vec::new(),
            n_bins: 2,
            missing_bin: 1,
        }
    } else {
        NumericBins {
            codes: vec![0; n_values],
            edges: Vec::new(),
            n_bins: 1,
            missing_bin: -1,
        }
    }
}

fn assign_from_sample(values: &[f64], sample: &[f64], requested_bins: usize) -> NumericBins {
    let mut sorted = sample.to_vec();
    sorted.retain(|value| value.is_finite());
    if sorted.is_empty() || requested_bins <= 1 {
        let any_missing = values.iter().any(|value| !value.is_finite());
        let bins = constant_bins(values.len(), any_missing);
        return paint_missing(values, bins);
    }
    sorted.sort_by(f64::total_cmp);
    let min_value = sorted[0];
    let max_value = sorted[sorted.len() - 1];
    if min_value == max_value && sample_covers_all(values, sample) {
        let any_missing = values.iter().any(|value| !value.is_finite());
        let bins = constant_bins(values.len(), any_missing);
        return paint_missing(values, bins);
    }

    let edges = quantile_edges(&sorted, requested_bins);
    let mut codes = vec![0; values.len()];
    let missing_bin = edges.len() as i32 + 1;
    let any_missing = paint_codes(values, &edges, missing_bin, &mut codes);
    if any_missing {
        NumericBins {
            n_bins: edges.len() + 2,
            missing_bin: missing_bin as isize,
            edges,
            codes,
        }
    } else {
        NumericBins {
            n_bins: edges.len() + 1,
            missing_bin: -1,
            edges,
            codes,
        }
    }
}

fn sample_covers_all(values: &[f64], sample: &[f64]) -> bool {
    let finite = values.iter().filter(|value| value.is_finite()).count();
    finite == sample.iter().filter(|value| value.is_finite()).count()
}

fn paint_missing(values: &[f64], mut bins: NumericBins) -> NumericBins {
    if bins.missing_bin < 0 {
        return bins;
    }
    let missing = i32::try_from(bins.missing_bin).unwrap_or(1);
    for (code, value) in bins.codes.iter_mut().zip(values) {
        if !value.is_finite() {
            *code = missing;
        }
    }
    bins
}

fn paint_codes(values: &[f64], edges: &[f64], missing_bin: i32, codes: &mut [i32]) -> bool {
    let mut any_missing = false;
    if values.len() >= 100_000 {
        let missing_flags: Vec<bool> = codes
            .par_chunks_mut(8_192)
            .enumerate()
            .map(|(chunk_index, chunk)| {
                let start = chunk_index * 8_192;
                let mut missing = false;
                for (offset, code) in chunk.iter_mut().enumerate() {
                    let value = values[start + offset];
                    if value.is_finite() {
                        *code = bin_right(edges, value);
                    } else {
                        *code = missing_bin;
                        missing = true;
                    }
                }
                missing
            })
            .collect();
        any_missing = missing_flags.into_iter().any(|flag| flag);
    } else {
        for (code, &value) in codes.iter_mut().zip(values) {
            if value.is_finite() {
                *code = bin_right(edges, value);
            } else {
                *code = missing_bin;
                any_missing = true;
            }
        }
    }
    any_missing
}

fn bin_right(edges: &[f64], value: f64) -> i32 {
    edges.partition_point(|edge| *edge <= value) as i32
}

fn quantile_edges(sorted: &[f64], requested_bins: usize) -> Vec<f64> {
    let mut edges = Vec::with_capacity(requested_bins.saturating_sub(1));
    for quantile in linspace_interior(requested_bins) {
        let edge = linear_quantile(sorted, quantile);
        if edge.is_finite() {
            edges.push(edge);
        }
    }
    edges.sort_by(f64::total_cmp);
    edges.dedup_by(|left, right| *left == *right);
    edges
}

/// `np.linspace(0.0, 1.0, bins + 1)[1:-1]`.
fn linspace_interior(bins: usize) -> Vec<f64> {
    if bins <= 1 {
        return Vec::new();
    }
    let points = bins + 1;
    let step = 1.0 / (points as f64 - 1.0);
    let mut grid = vec![0.0; points];
    for (index, slot) in grid.iter_mut().enumerate() {
        *slot = step * index as f64;
    }
    grid[points - 1] = 1.0;
    grid[1..points - 1].to_vec()
}

/// NumPy's linear quantile, including the `t >= 0.5` interpolation branch.
pub fn linear_quantile(sorted: &[f64], quantile: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let position = (n - 1) as f64 * quantile;
    if position >= (n - 1) as f64 {
        return sorted[n - 1];
    }
    if position <= 0.0 {
        return sorted[0];
    }
    let previous = position.floor() as usize;
    let gamma = position - previous as f64;
    let left = sorted[previous];
    let right = sorted[previous + 1];
    let span = right - left;
    if gamma >= 0.5 {
        right - span * (1.0 - gamma)
    } else {
        left + span * gamma
    }
}

#[cfg(test)]
mod tests {
    use super::{linear_quantile, numeric_bins};

    #[test]
    fn linear_quantile_matches_numpy_half_weights() {
        let sorted = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(linear_quantile(&sorted, 0.25), 1.5);
        assert_eq!(linear_quantile(&sorted, 0.5), 3.0);
        assert_eq!(linear_quantile(&sorted, 0.75), 4.5);
    }

    #[test]
    fn constant_and_missing_columns_match_the_python_rules() {
        let missing = numeric_bins(&[f64::NAN, f64::INFINITY], None, 4);
        assert_eq!(missing.codes, vec![0, 0]);
        assert_eq!(missing.n_bins, 1);
        assert_eq!(missing.missing_bin, 0);

        let constant = numeric_bins(&[2.0, 2.0, f64::NAN], None, 4);
        assert_eq!(constant.codes, vec![0, 0, 1]);
        assert_eq!(constant.edges, Vec::<f64>::new());
        assert_eq!(constant.n_bins, 2);
        assert_eq!(constant.missing_bin, 1);
    }

    #[test]
    fn right_sided_bins_follow_searchsorted() {
        let values = [0.0, 1.5, 3.0, 4.5, 7.0, f64::NAN];
        let bins = numeric_bins(&values, None, 4);
        assert_eq!(bins.edges, vec![1.5, 3.0, 4.5]);
        assert_eq!(bins.codes, vec![0, 1, 2, 3, 3, 4]);
        assert_eq!(bins.n_bins, 5);
        assert_eq!(bins.missing_bin, 4);
    }
}
