//! Native VARCLUS partition search.
//!
//! The Python layer keeps the scikit-learn API and diagnostic DataFrames.
//! All iterative spectral splitting, quartimax initialization, reassignment,
//! and cluster-objective evaluation run here in Rust.

use faer::{Mat, Side};

const EPS: f64 = f64::EPSILON;
const MOVE_TOLERANCE: f64 = 1e-10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    Principal,
    Centroid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    Fast,
    Balanced,
    Exact,
}

#[derive(Clone, Debug)]
struct EigenInfo {
    lam1: f64,
    lam2: f64,
    v1: Vec<f64>,
    v2: Vec<f64>,
}

#[inline]
fn at(matrix: &[f64], width: usize, row: usize, col: usize) -> f64 {
    matrix[row * width + col]
}

fn submatrix(matrix: &[f64], width: usize, cluster: &[usize]) -> Mat<f64> {
    Mat::from_fn(cluster.len(), cluster.len(), |i, j| {
        at(matrix, width, cluster[i], cluster[j])
    })
}

fn eigen_info(
    matrix: &[f64],
    width: usize,
    cluster: &[usize],
) -> Result<EigenInfo, String> {
    if cluster.is_empty() {
        return Err("cannot eigendecompose an empty cluster".to_string());
    }
    if cluster.len() == 1 {
        return Ok(EigenInfo {
            lam1: at(matrix, width, cluster[0], cluster[0]),
            lam2: 0.0,
            v1: vec![1.0],
            v2: vec![0.0],
        });
    }

    let sub = submatrix(matrix, width, cluster);
    let evd = sub
        .self_adjoint_eigen(Side::Lower)
        .map_err(|error| format!("native VARCLUS eigendecomposition failed: {error:?}"))?;
    let diag = evd.S();
    let vectors = evd.U();
    let n = cluster.len();
    let lam1 = diag[n - 1];
    let lam2 = diag[n - 2];
    let mut v1 = vec![0.0; n];
    let mut v2 = vec![0.0; n];
    for i in 0..n {
        v1[i] = vectors[(i, n - 1)];
        v2[i] = vectors[(i, n - 2)];
    }
    Ok(EigenInfo {
        lam1,
        lam2,
        v1,
        v2,
    })
}

fn centroid_component(
    matrix: &[f64],
    width: usize,
    cluster: &[usize],
) -> (Vec<f64>, f64) {
    let n = cluster.len().max(1);
    let weight = 1.0 / (n as f64).sqrt();
    let vector = vec![weight; cluster.len()];
    let mut quad = 0.0;
    for &row in cluster {
        for &col in cluster {
            quad += at(matrix, width, row, col) / n as f64;
        }
    }
    (vector, quad)
}

fn component_vector(
    matrix: &[f64],
    width: usize,
    cluster: &[usize],
    component: Component,
) -> Result<(Vec<f64>, f64), String> {
    match component {
        Component::Centroid => Ok(centroid_component(matrix, width, cluster)),
        Component::Principal => {
            let eig = eigen_info(matrix, width, cluster)?;
            Ok((eig.v1, eig.lam1))
        }
    }
}

fn quadratic_form(sub: &Mat<f64>, vector: &[f64]) -> f64 {
    let mut value = 0.0;
    for i in 0..vector.len() {
        for j in 0..vector.len() {
            value += vector[i] * sub[(i, j)] * vector[j];
        }
    }
    value
}

fn component_correlations(sub: &Mat<f64>, vector: &[f64]) -> Vec<f64> {
    let variance = quadratic_form(sub, vector);
    if variance <= EPS {
        return vec![0.0; vector.len()];
    }
    let scale = variance.sqrt();
    (0..vector.len())
        .map(|i| {
            let mut covariance = 0.0;
            for (j, &weight) in vector.iter().enumerate() {
                covariance += sub[(i, j)] * weight;
            }
            covariance / scale
        })
        .collect()
}

fn quartimax_two(v1: &[f64], v2: &[f64]) -> (Vec<f64>, Vec<f64>) {
    if v1.len() <= 1 {
        return (v1.to_vec(), v2.to_vec());
    }
    let mut best_objective = f64::NEG_INFINITY;
    let mut best_cos = 1.0;
    let mut best_sin = 0.0;
    for step in 0..181 {
        let angle =
            -std::f64::consts::FRAC_PI_4 + step as f64 * std::f64::consts::FRAC_PI_2 / 180.0;
        let cos = angle.cos();
        let sin = angle.sin();
        let mut objective = 0.0;
        for i in 0..v1.len() {
            let first = v1[i] * cos + v2[i] * sin;
            let second = -v1[i] * sin + v2[i] * cos;
            objective += first.powi(4) + second.powi(4);
        }
        if objective > best_objective {
            best_objective = objective;
            best_cos = cos;
            best_sin = sin;
        }
    }

    let mut first = vec![0.0; v1.len()];
    let mut second = vec![0.0; v1.len()];
    for i in 0..v1.len() {
        first[i] = v1[i] * best_cos + v2[i] * best_sin;
        second[i] = -v1[i] * best_sin + v2[i] * best_cos;
    }
    (first, second)
}

fn initial_split(
    matrix: &[f64],
    width: usize,
    cluster: &[usize],
) -> Result<(Vec<usize>, Vec<usize>), String> {
    let eig = eigen_info(matrix, width, cluster)?;
    let sub = submatrix(matrix, width, cluster);
    let (rot1, rot2) = quartimax_two(&eig.v1, &eig.v2);
    let c1: Vec<f64> = component_correlations(&sub, &rot1)
        .into_iter()
        .map(f64::abs)
        .collect();
    let c2: Vec<f64> = component_correlations(&sub, &rot2)
        .into_iter()
        .map(f64::abs)
        .collect();

    let mut left = Vec::new();
    let mut right = Vec::new();
    for (index, &feature) in cluster.iter().enumerate() {
        if c1[index] >= c2[index] {
            left.push(feature);
        } else {
            right.push(feature);
        }
    }

    if left.is_empty() || right.is_empty() {
        let mut order: Vec<usize> = (0..cluster.len()).collect();
        order.sort_by(|&a, &b| (c1[a] - c2[a]).total_cmp(&(c1[b] - c2[b])));
        let midpoint = (order.len() / 2).max(1);
        right = order[..midpoint].iter().map(|&i| cluster[i]).collect();
        left = order[midpoint..].iter().map(|&i| cluster[i]).collect();
    }
    Ok((left, right))
}

fn objective(
    matrix: &[f64],
    width: usize,
    left: &[usize],
    right: &[usize],
    component: Component,
) -> Result<f64, String> {
    let mut total = 0.0;
    for cluster in [left, right] {
        if !cluster.is_empty() {
            total += component_vector(matrix, width, cluster, component)?.1;
        }
    }
    Ok(total)
}

fn feature_score(
    matrix: &[f64],
    width: usize,
    feature: usize,
    cluster: &[usize],
    vector: &[f64],
    variance: f64,
) -> f64 {
    if variance <= EPS {
        return 0.0;
    }
    let mut covariance = 0.0;
    for (local, &member) in cluster.iter().enumerate() {
        covariance += at(matrix, width, feature, member) * vector[local];
    }
    covariance * covariance / variance.max(EPS)
}

fn refine_split(
    matrix: &[f64],
    width: usize,
    mut left: Vec<usize>,
    mut right: Vec<usize>,
    quality: Quality,
    component: Component,
) -> Result<(Vec<usize>, Vec<usize>), String> {
    let all_features: Vec<usize> = left.iter().chain(&right).copied().collect();
    let max_iter = match quality {
        Quality::Fast => 8,
        Quality::Balanced => 20,
        Quality::Exact => 30,
    };

    for _ in 0..max_iter {
        let mut old_left = left.clone();
        let mut old_right = right.clone();
        old_left.sort_unstable();
        old_right.sort_unstable();

        let (left_vector, left_variance) =
            component_vector(matrix, width, &left, component)?;
        let (right_vector, right_variance) =
            component_vector(matrix, width, &right, component)?;

        let mut left_scores = vec![0.0; width];
        let mut right_scores = vec![0.0; width];
        for &feature in &all_features {
            left_scores[feature] = feature_score(
                matrix,
                width,
                feature,
                &left,
                &left_vector,
                left_variance,
            );
            right_scores[feature] = feature_score(
                matrix,
                width,
                feature,
                &right,
                &right_vector,
                right_variance,
            );
        }

        let proposed_left: Vec<usize> = all_features
            .iter()
            .copied()
            .filter(|&feature| left_scores[feature] >= right_scores[feature])
            .collect();
        let proposed_right: Vec<usize> = all_features
            .iter()
            .copied()
            .filter(|&feature| left_scores[feature] < right_scores[feature])
            .collect();
        if !proposed_left.is_empty() && !proposed_right.is_empty() {
            left = proposed_left;
            right = proposed_right;
        }

        if quality != Quality::Fast {
            let mut current = objective(matrix, width, &left, &right, component)?;
            let mut ambiguity = all_features.clone();
            ambiguity.sort_by(|&a, &b| {
                (left_scores[a] - right_scores[a])
                    .abs()
                    .total_cmp(&(left_scores[b] - right_scores[b]).abs())
            });
            if quality == Quality::Balanced {
                let cap = ((all_features.len() as f64).sqrt() * 2.0) as usize;
                ambiguity.truncate(cap.max(8).min(ambiguity.len()));
            }

            let mut improved = true;
            while improved {
                improved = false;
                for &feature in &ambiguity {
                    let in_left = left.contains(&feature);
                    let (candidate_left, candidate_right): (Vec<usize>, Vec<usize>) =
                        if in_left && left.len() > 1 {
                            (
                                left.iter()
                                    .copied()
                                    .filter(|&f| f != feature)
                                    .collect::<Vec<usize>>(),
                                right.iter()
                                    .copied()
                                    .chain(std::iter::once(feature))
                                    .collect::<Vec<usize>>(),
                            )
                        } else if !in_left && right.len() > 1 {
                            (
                                left.iter()
                                    .copied()
                                    .chain(std::iter::once(feature))
                                    .collect::<Vec<usize>>(),
                                right.iter()
                                    .copied()
                                    .filter(|&f| f != feature)
                                    .collect::<Vec<usize>>(),
                            )
                        } else {
                            continue;
                        };
                    let candidate = objective(
                        matrix,
                        width,
                        &candidate_left,
                        &candidate_right,
                        component,
                    )?;
                    if candidate > current + MOVE_TOLERANCE {
                        left = candidate_left;
                        right = candidate_right;
                        current = candidate;
                        improved = true;
                    }
                }
            }
        }

        let mut new_left = left.clone();
        let mut new_right = right.clone();
        new_left.sort_unstable();
        new_right.sort_unstable();
        if new_left == old_left && new_right == old_right {
            break;
        }
    }

    left.sort_unstable();
    right.sort_unstable();
    Ok((left, right))
}

fn explained_proportion(
    matrix: &[f64],
    width: usize,
    cluster: &[usize],
    component: Component,
) -> Result<f64, String> {
    if cluster.is_empty() {
        return Ok(0.0);
    }
    let variance = component_vector(matrix, width, cluster, component)?.1;
    let trace: f64 = cluster
        .iter()
        .map(|&feature| at(matrix, width, feature, feature))
        .sum();
    Ok(if trace > EPS { variance / trace } else { 0.0 })
}

#[allow(clippy::too_many_arguments)]
pub fn cluster_partition(
    matrix: &[f64],
    width: usize,
    max_second_eigenvalue: Option<f64>,
    proportion: Option<f64>,
    max_clusters: Option<usize>,
    quality: Quality,
    component: Component,
) -> Result<Vec<Vec<usize>>, String> {
    if matrix.len() != width.saturating_mul(width) {
        return Err("correlation matrix buffer does not match its shape".to_string());
    }
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err("correlation matrix contains non-finite values".to_string());
    }
    if width == 0 {
        return Ok(Vec::new());
    }

    let mut clusters = vec![(0..width).collect::<Vec<_>>()];
    loop {
        if max_clusters.is_some_and(|limit| clusters.len() >= limit) {
            break;
        }

        let mut eig_candidate: Option<(f64, usize)> = None;
        let mut prop_candidate: Option<(f64, usize)> = None;
        for (index, cluster) in clusters.iter().enumerate() {
            if cluster.len() <= 1 {
                continue;
            }
            if let Some(limit) = max_second_eigenvalue {
                let second = eigen_info(matrix, width, cluster)?.lam2;
                if second > limit
                    && eig_candidate
                        .as_ref()
                        .is_none_or(|(best, _)| second > *best)
                {
                    eig_candidate = Some((second, index));
                }
            }
            if let Some(limit) = proportion {
                let explained =
                    explained_proportion(matrix, width, cluster, component)?;
                if explained < limit
                    && prop_candidate
                        .as_ref()
                        .is_none_or(|(best, _)| explained < *best)
                {
                    prop_candidate = Some((explained, index));
                }
            }
        }

        let split_index = if let Some((_, index)) = eig_candidate {
            index
        } else if let Some((_, index)) = prop_candidate {
            index
        } else {
            break;
        };

        let source = clusters.remove(split_index);
        let (left, right) = initial_split(matrix, width, &source)?;
        let (left, right) =
            refine_split(matrix, width, left, right, quality, component)?;
        if left.is_empty() || right.is_empty() {
            return Err("native VARCLUS produced an empty split".to_string());
        }
        clusters.insert(split_index, left);
        clusters.push(right);
    }

    Ok(clusters)
}

#[cfg(test)]
mod tests {
    use super::{cluster_partition, Component, Quality};

    #[test]
    fn separates_two_correlated_blocks() {
        let matrix = vec![
            1.0, 0.9, 0.1, 0.1,
            0.9, 1.0, 0.1, 0.1,
            0.1, 0.1, 1.0, 0.9,
            0.1, 0.1, 0.9, 1.0,
        ];
        let clusters = cluster_partition(
            &matrix,
            4,
            Some(0.5),
            None,
            None,
            Quality::Balanced,
            Component::Principal,
        )
        .expect("native clustering should succeed");
        assert_eq!(clusters.len(), 2);
        let mut normalized = clusters;
        for cluster in &mut normalized {
            cluster.sort_unstable();
        }
        normalized.sort();
        assert_eq!(normalized, vec![vec![0, 1], vec![2, 3]]);
    }
}
