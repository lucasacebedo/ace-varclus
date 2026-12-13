//! Native residual-complementarity state for representative selection.
//!
//! Python decides cluster ordering and how many representatives to retain.
//! This state owns the standardized sampled feature matrix and residual target,
//! so repeated candidate scoring and orthogonal residual updates stay in Rust.

use std::collections::HashMap;

use numpy::{
    IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

const EPS: f64 = f64::EPSILON;

#[pyclass]
pub struct IncrementalResidualState {
    rows: usize,
    cols: usize,
    values: Vec<f64>,
    residual: Vec<f64>,
    positions: HashMap<usize, usize>,
}

impl IncrementalResidualState {
    fn build(
        matrix: &[f64],
        n_rows: usize,
        n_cols: usize,
        target: &[f64],
        row_indices: &[usize],
        feature_indices: &[usize],
    ) -> Result<Self, String> {
        if matrix.len() != n_rows.saturating_mul(n_cols) {
            return Err("representative matrix buffer does not match shape".to_string());
        }
        if target.len() != n_rows {
            return Err("target length must match matrix rows".to_string());
        }
        if row_indices.is_empty() || feature_indices.is_empty() {
            return Err("residual state requires at least one row and feature".to_string());
        }
        if row_indices.iter().any(|&row| row >= n_rows) {
            return Err("row index out of range".to_string());
        }
        if feature_indices.iter().any(|&col| col >= n_cols) {
            return Err("feature index out of range".to_string());
        }

        let rows = row_indices.len();
        let cols = feature_indices.len();
        let mut values = vec![0.0; rows.saturating_mul(cols)];

        // Standardize each selected feature on the sampled rows.
        values
            .par_chunks_mut(rows)
            .enumerate()
            .for_each(|(local_col, output)| {
                let col = feature_indices[local_col];
                let mean = row_indices
                    .iter()
                    .map(|&row| matrix[row * n_cols + col])
                    .sum::<f64>()
                    / rows as f64;
                let variance = row_indices
                    .iter()
                    .map(|&row| {
                        let delta = matrix[row * n_cols + col] - mean;
                        delta * delta
                    })
                    .sum::<f64>()
                    / rows as f64;
                let scale = variance.sqrt();
                let denom = if scale > EPS { scale } else { 1.0 };
                for (slot, &row) in output.iter_mut().zip(row_indices) {
                    *slot = (matrix[row * n_cols + col] - mean) / denom;
                }
            });

        let target_mean = row_indices.iter().map(|&row| target[row]).sum::<f64>()
            / rows as f64;
        let target_variance = row_indices
            .iter()
            .map(|&row| {
                let delta = target[row] - target_mean;
                delta * delta
            })
            .sum::<f64>()
            / rows as f64;
        let target_scale = target_variance.sqrt();
        if target_scale <= EPS {
            return Err("target sample has no variation".to_string());
        }
        let residual = row_indices
            .iter()
            .map(|&row| (target[row] - target_mean) / target_scale)
            .collect();

        let positions = feature_indices
            .iter()
            .enumerate()
            .map(|(position, &feature)| (feature, position))
            .collect();

        Ok(Self {
            rows,
            cols,
            values,
            residual,
            positions,
        })
    }

    #[inline]
    fn column(&self, position: usize) -> &[f64] {
        let start = position * self.rows;
        &self.values[start..start + self.rows]
    }

    fn scores_impl(&self, feature_indices: &[usize]) -> Vec<f64> {
        let denominator = self.rows.max(1) as f64;
        feature_indices
            .par_iter()
            .map(|feature| {
                let Some(&position) = self.positions.get(feature) else {
                    return 0.0;
                };
                let dot = self
                    .column(position)
                    .iter()
                    .zip(&self.residual)
                    .map(|(&x, &r)| x * r)
                    .sum::<f64>()
                    .abs()
                    / denominator;
                dot.clamp(0.0, 1.0)
            })
            .collect()
    }

    fn update_impl(&mut self, feature_index: usize) {
        let Some(&position) = self.positions.get(&feature_index) else {
            return;
        };
        let start = position * self.rows;
        let end = start + self.rows;
        let column = &self.values[start..end];
        let denominator = column.iter().map(|value| value * value).sum::<f64>();
        if denominator <= EPS {
            return;
        }
        let coefficient = column
            .iter()
            .zip(&self.residual)
            .map(|(&x, &r)| x * r)
            .sum::<f64>()
            / denominator;
        for (residual, &x) in self.residual.iter_mut().zip(column) {
            *residual -= coefficient * x;
        }
    }
}

#[pymethods]
impl IncrementalResidualState {
    fn scores<'py>(
        &self,
        py: Python<'py>,
        feature_indices: Vec<usize>,
    ) -> Bound<'py, PyArray1<f64>> {
        let scores = py.detach(|| self.scores_impl(&feature_indices));
        scores.into_pyarray(py)
    }

    fn update(&mut self, feature_index: usize) {
        self.update_impl(feature_index);
    }

    #[getter]
    fn n_rows(&self) -> usize {
        self.rows
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.cols
    }
}

#[pyfunction]
pub fn prepare_incremental_residual(
    matrix: PyReadonlyArray2<'_, f64>,
    target: PyReadonlyArray1<'_, f64>,
    row_indices: Vec<usize>,
    feature_indices: Vec<usize>,
) -> PyResult<IncrementalResidualState> {
    if matrix.shape().len() != 2 {
        return Err(PyValueError::new_err(
            "representative matrix must be two-dimensional",
        ));
    }
    let n_rows = matrix.shape()[0];
    let n_cols = matrix.shape()[1];
    let matrix_values = matrix.as_slice().map_err(|_| {
        PyValueError::new_err("representative matrix must be C-contiguous")
    })?;
    let target_values = target.as_slice().map_err(|_| {
        PyValueError::new_err("target must be contiguous")
    })?;

    IncrementalResidualState::build(
        matrix_values,
        n_rows,
        n_cols,
        target_values,
        &row_indices,
        &feature_indices,
    )
    .map_err(PyRuntimeError::new_err)
}

#[cfg(test)]
mod tests {
    use super::IncrementalResidualState;

    #[test]
    fn scores_and_residual_update_are_finite() {
        let rows = 100;
        let cols = 3;
        let mut matrix = vec![0.0; rows * cols];
        let mut target = vec![0.0; rows];
        for row in 0..rows {
            let x = row as f64 / rows as f64;
            matrix[row * cols] = x;
            matrix[row * cols + 1] = x * 0.9 + (row % 7) as f64 * 0.01;
            matrix[row * cols + 2] = (row % 11) as f64;
            target[row] = f64::from(row >= 50);
        }
        let indices: Vec<usize> = (0..rows).collect();
        let mut state = IncrementalResidualState::build(
            &matrix,
            rows,
            cols,
            &target,
            &indices,
            &[0, 1, 2],
        )
        .expect("state should build");
        let before = state.scores_impl(&[0, 1, 2]);
        assert!(before.iter().all(|value| value.is_finite()));
        state.update_impl(0);
        let after = state.scores_impl(&[0, 1, 2]);
        assert!(after.iter().all(|value| value.is_finite()));
        assert!(after[0] <= before[0] + 1e-12);
    }
}
