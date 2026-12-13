//! Native collapse projector for expanded encodings.
//!
//! Multiclass one-vs-rest encodings can produce several numeric columns for a
//! single original feature. This module learns one stable axis per original
//! feature in Rust and reuses it at transform time.

use faer::{Mat, Side};
use numpy::{
    IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyAny;

const EPS: f64 = f64::EPSILON;

#[derive(Clone)]
enum ColumnState {
    Single {
        index: usize,
    },
    Svd {
        indices: Vec<usize>,
        mean: Vec<f64>,
        scale: Vec<f64>,
        direction: Vec<f64>,
    },
    Mean {
        indices: Vec<usize>,
        mean: Vec<f64>,
        scale: Vec<f64>,
    },
}

#[pyclass]
pub struct CollapseProjectorNative {
    columns: Vec<ColumnState>,
    input_width: usize,
}

fn canonicalize_direction(mut direction: Vec<f64>) -> Vec<f64> {
    let pivot = direction
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
        .map(|(index, _)| index);
    if pivot
        .map(|index| direction[index].is_sign_negative())
        .unwrap_or(false)
    {
        for value in &mut direction {
            *value = -*value;
        }
    }
    direction
}

fn leading_direction(covariance: &[f64], width: usize) -> Result<Vec<f64>, String> {
    let matrix = Mat::from_fn(width, width, |row, col| {
        covariance[row * width + col]
    });
    let evd = matrix
        .self_adjoint_eigen(Side::Lower)
        .map_err(|error| format!("collapse eigendecomposition failed: {error:?}"))?;
    let vectors = evd.U();
    let last = width - 1;
    Ok(canonicalize_direction(
        (0..width).map(|row| vectors[(row, last)]).collect(),
    ))
}

impl CollapseProjectorNative {
    fn build(
        values: &[f64],
        n_rows: usize,
        n_cols: usize,
        groups: &[i64],
        n_groups: usize,
    ) -> Result<(Self, Vec<f64>), String> {
        if values.len() != n_rows.saturating_mul(n_cols) {
            return Err("encoded matrix buffer does not match shape".to_string());
        }
        if groups.len() != n_cols {
            return Err("group vector length must match encoded width".to_string());
        }
        if groups
            .iter()
            .any(|&group| group < 0 || group as usize >= n_groups)
        {
            return Err("group vector contains an out-of-range group".to_string());
        }

        let mut columns = Vec::with_capacity(n_groups);
        let mut projected = vec![0.0; n_rows.saturating_mul(n_groups)];

        for group_id in 0..n_groups {
            let indices: Vec<usize> = groups
                .iter()
                .enumerate()
                .filter_map(|(index, &group)| {
                    (group as usize == group_id).then_some(index)
                })
                .collect();
            if indices.is_empty() {
                return Err(format!("group {group_id} has no encoded columns"));
            }
            if indices.len() == 1 {
                let index = indices[0];
                for row in 0..n_rows {
                    projected[row * n_groups + group_id] =
                        values[row * n_cols + index];
                }
                columns.push(ColumnState::Single { index });
                continue;
            }

            let width = indices.len();
            let mut mean = vec![0.0; width];
            for (local, &column) in indices.iter().enumerate() {
                mean[local] = (0..n_rows)
                    .map(|row| values[row * n_cols + column])
                    .sum::<f64>()
                    / n_rows.max(1) as f64;
            }

            let mut scale = vec![1.0; width];
            for (local, &column) in indices.iter().enumerate() {
                let variance = (0..n_rows)
                    .map(|row| {
                        let delta = values[row * n_cols + column] - mean[local];
                        delta * delta
                    })
                    .sum::<f64>()
                    / n_rows.max(1) as f64;
                let standard_deviation = variance.sqrt();
                if standard_deviation > EPS {
                    scale[local] = standard_deviation;
                }
            }

            let mut covariance = vec![0.0; width * width];
            for left in 0..width {
                for right in 0..=left {
                    let mut sum = 0.0;
                    for row in 0..n_rows {
                        let lhs =
                            (values[row * n_cols + indices[left]] - mean[left])
                                / scale[left];
                        let rhs =
                            (values[row * n_cols + indices[right]] - mean[right])
                                / scale[right];
                        sum += lhs * rhs;
                    }
                    covariance[left * width + right] = sum;
                    covariance[right * width + left] = sum;
                }
            }

            match leading_direction(&covariance, width) {
                Ok(direction) => {
                    for row in 0..n_rows {
                        let mut score = 0.0;
                        for local in 0..width {
                            score +=
                                (values[row * n_cols + indices[local]] - mean[local])
                                    / scale[local]
                                    * direction[local];
                        }
                        projected[row * n_groups + group_id] = score;
                    }
                    columns.push(ColumnState::Svd {
                        indices,
                        mean,
                        scale,
                        direction,
                    });
                }
                Err(_) => {
                    for row in 0..n_rows {
                        let mut score = 0.0;
                        for local in 0..width {
                            score +=
                                (values[row * n_cols + indices[local]] - mean[local])
                                    / scale[local];
                        }
                        projected[row * n_groups + group_id] =
                            score / width as f64;
                    }
                    columns.push(ColumnState::Mean {
                        indices,
                        mean,
                        scale,
                    });
                }
            }
        }

        Ok((
            Self {
                columns,
                input_width: n_cols,
            },
            projected,
        ))
    }

    fn transform_impl(
        &self,
        values: &[f64],
        n_rows: usize,
        n_cols: usize,
    ) -> Result<Vec<f64>, String> {
        if n_cols != self.input_width
            || values.len() != n_rows.saturating_mul(n_cols)
        {
            return Err("encoded transform matrix has incompatible shape".to_string());
        }
        let n_groups = self.columns.len();
        let mut projected = vec![0.0; n_rows.saturating_mul(n_groups)];

        for (group_id, state) in self.columns.iter().enumerate() {
            match state {
                ColumnState::Single { index } => {
                    for row in 0..n_rows {
                        projected[row * n_groups + group_id] =
                            values[row * n_cols + index];
                    }
                }
                ColumnState::Svd {
                    indices,
                    mean,
                    scale,
                    direction,
                } => {
                    for row in 0..n_rows {
                        let mut score = 0.0;
                        for local in 0..indices.len() {
                            score +=
                                (values[row * n_cols + indices[local]] - mean[local])
                                    / scale[local]
                                    * direction[local];
                        }
                        projected[row * n_groups + group_id] = score;
                    }
                }
                ColumnState::Mean {
                    indices,
                    mean,
                    scale,
                } => {
                    for row in 0..n_rows {
                        let mut score = 0.0;
                        for local in 0..indices.len() {
                            score +=
                                (values[row * n_cols + indices[local]] - mean[local])
                                    / scale[local];
                        }
                        projected[row * n_groups + group_id] =
                            score / indices.len() as f64;
                    }
                }
            }
        }
        Ok(projected)
    }

    fn transform_python_array(
        &self,
        encoded: &Bound<'_, PyAny>,
    ) -> PyResult<(usize, Vec<f64>)> {
        if let Ok(array) = encoded.extract::<PyReadonlyArray2<'_, f64>>() {
            let shape = array.shape();
            let rows = shape[0];
            let cols = shape[1];
            let projected = if let Ok(values) = array.as_slice() {
                self.transform_impl(values, rows, cols)
            } else {
                let values: Vec<f64> = array.as_array().iter().copied().collect();
                self.transform_impl(&values, rows, cols)
            }
            .map_err(PyRuntimeError::new_err)?;
            return Ok((rows, projected));
        }

        if let Ok(array) = encoded.extract::<PyReadonlyArray2<'_, f32>>() {
            let shape = array.shape();
            let rows = shape[0];
            let cols = shape[1];
            let values: Vec<f64> = array
                .as_array()
                .iter()
                .map(|&value| f64::from(value))
                .collect();
            let projected = self
                .transform_impl(&values, rows, cols)
                .map_err(PyRuntimeError::new_err)?;
            return Ok((rows, projected));
        }

        Err(PyValueError::new_err(
            "encoded transform matrix must be a two-dimensional float32 or float64 NumPy array",
        ))
    }
}

#[pymethods]
impl CollapseProjectorNative {
    fn transform<'py>(
        &self,
        py: Python<'py>,
        encoded: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (rows, projected) = self.transform_python_array(encoded)?;
        let array = numpy::ndarray::Array2::from_shape_vec(
            (rows, self.columns.len()),
            projected,
        )
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(array.into_pyarray(py))
    }

    #[getter]
    fn n_groups(&self) -> usize {
        self.columns.len()
    }
}

#[pyfunction]
pub fn fit_collapse_projector<'py>(
    py: Python<'py>,
    encoded: PyReadonlyArray2<'py, f64>,
    groups: PyReadonlyArray1<'py, i64>,
    n_groups: usize,
) -> PyResult<(CollapseProjectorNative, Bound<'py, PyArray2<f64>>)> {
    let shape = encoded.shape();
    if shape.len() != 2 {
        return Err(PyValueError::new_err(
            "encoded matrix must be two-dimensional",
        ));
    }
    let rows = shape[0];
    let cols = shape[1];
    let values = encoded.as_slice().map_err(|_| {
        PyValueError::new_err("encoded matrix must be C-contiguous")
    })?;
    let groups = groups.as_slice().map_err(|_| {
        PyValueError::new_err("group vector must be contiguous")
    })?;
    let (projector, projected) = CollapseProjectorNative::build(
        values,
        rows,
        cols,
        groups,
        n_groups,
    )
    .map_err(PyRuntimeError::new_err)?;
    let array = numpy::ndarray::Array2::from_shape_vec(
        (rows, n_groups),
        projected,
    )
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok((projector, array.into_pyarray(py)))
}

#[cfg(test)]
mod tests {
    use super::{canonicalize_direction, CollapseProjectorNative};

    #[test]
    fn canonical_direction_has_positive_dominant_loading() {
        let direction = canonicalize_direction(vec![-0.2, -0.9, 0.3]);
        assert_eq!(direction, vec![0.2, 0.9, -0.3]);
    }

    #[test]
    fn collapses_multicolumn_groups_without_nonfinite_values() {
        let rows = 100;
        let cols = 4;
        let groups = vec![0, 0, 1, 1];
        let mut values = vec![0.0; rows * cols];
        for row in 0..rows {
            let x = row as f64 / rows as f64;
            values[row * cols] = x;
            values[row * cols + 1] = x * 0.8;
            values[row * cols + 2] = (row % 7) as f64;
            values[row * cols + 3] = (row % 7) as f64 * 0.5;
        }
        let (_, projected) =
            CollapseProjectorNative::build(&values, rows, cols, &groups, 2)
                .expect("collapse should succeed");
        assert_eq!(projected.len(), rows * 2);
        assert!(projected.iter().all(|value| value.is_finite()));
    }
}
