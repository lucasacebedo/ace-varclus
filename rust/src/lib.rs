mod binning;
mod categorical;
mod clustering;
mod collapse;
mod cpu;
mod encoding;
mod gpu;
mod optimal;
mod selection;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;


fn output_rows_to_usize(
    rows: Option<PyReadonlyArray1<'_, i64>>,
    length: usize,
) -> PyResult<Option<Vec<usize>>> {
    let Some(rows) = rows else {
        return Ok(None);
    };
    let raw = rows.as_slice()?;
    let mut converted = Vec::with_capacity(raw.len());
    for &row in raw {
        if row < 0 {
            return Err(PyValueError::new_err(
                "output_rows cannot contain negative indices",
            ));
        }
        let index = usize::try_from(row)
            .map_err(|_| PyValueError::new_err("output_rows index overflow"))?;
        if index >= length {
            return Err(PyValueError::new_err(
                "output_rows contains an out-of-range index",
            ));
        }
        converted.push(index);
    }
    Ok(Some(converted))
}

fn encoding_to_dict<'py>(
    py: Python<'py>,
    result: encoding::EncodingOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    if result.full_cols == 1 {
        dict.set_item("full_encoding", result.full.into_pyarray(py))?;
    } else {
        let array = numpy::ndarray::Array2::from_shape_vec(
            (result.full_rows, result.full_cols),
            result.full,
        )
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        dict.set_item("full_encoding", array.into_pyarray(py))?;
    }
    dict.set_item("unknown_encoding", result.unknown.into_pyarray(py))?;
    if result.oof_cols == 1 {
        dict.set_item("oof", result.oof.into_pyarray(py))?;
    } else {
        let rows = result.oof.len() / result.oof_cols;
        let array = numpy::ndarray::Array2::from_shape_vec(
            (rows, result.oof_cols),
            result.oof,
        )
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        dict.set_item("oof", array.into_pyarray(py))?;
    }
    dict.set_item("alpha", result.alpha)?;
    dict.set_item("loss", result.loss)?;
    dict.set_item("selection_loss", result.selection_loss)?;
    dict.set_item("baseline_loss", result.baseline_loss)?;
    dict.set_item("quality", result.quality)?;
    if let Some(value) = result.information_value {
        dict.set_item("information_value", value)?;
    }
    if let Some(value) = result.mutual_information {
        dict.set_item("mutual_information", value)?;
    }
    if let Some(value) = result.raw_loss {
        dict.set_item("raw_loss", value)?;
    }
    dict.set_item("engine", "rust_native_codes")?;
    Ok(dict)
}

type NumericBinResult<'py> = PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    usize,
    isize,
)>;

fn ensure_rectangular(len: usize, rows: usize, cols: usize) -> Result<(), &'static str> {
    let cells = rows
        .checked_mul(cols)
        .ok_or("correlation dimensions overflow")?;
    if len != cells {
        return Err("correlation input length does not match its shape");
    }
    // The kernel also allocates the dense p by p result.
    if cols.checked_mul(cols).is_none() {
        return Err("correlation dimensions overflow");
    }
    Ok(())
}

#[pyfunction]
fn native_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pyfunction]
fn gpu_info() -> (bool, String, String, String) {
    match gpu::discover_gpu() {
        Ok(info) => (true, info.name, info.backend, info.device_type),
        Err(error) => (false, String::new(), String::new(), error),
    }
}

#[pyfunction]
fn correlation_cpu<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = x.shape();
    let rows = shape[0];
    let cols = shape[1];
    let owned = x.as_array().to_owned();
    let data = owned
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("X could not be made contiguous."))?;
    ensure_rectangular(data.len(), rows, cols).map_err(PyValueError::new_err)?;

    let result = py.detach(|| cpu::correlation(data, rows, cols));
    let array = numpy::ndarray::Array2::from_shape_vec((cols, cols), result)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(array.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (values, requested_bins, sample=None))]
fn numeric_bin_codes<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    requested_bins: usize,
    sample: Option<PyReadonlyArray1<'py, f64>>,
) -> NumericBinResult<'py> {
    let owned_values = values.as_slice()?.to_vec();
    let owned_sample = match sample {
        Some(sample) => Some(sample.as_slice()?.to_vec()),
        None => None,
    };
    let bins =
        py.detach(|| binning::numeric_bins(&owned_values, owned_sample.as_deref(), requested_bins));
    Ok((
        bins.codes.into_pyarray(py),
        bins.edges.into_pyarray(py),
        bins.n_bins,
        bins.missing_bin,
    ))
}


#[pyfunction]
fn assign_numeric_edges<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    edges: PyReadonlyArray1<'py, f64>,
    missing_bin: isize,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let owned_values = values.as_slice()?.to_vec();
    let owned_edges = edges.as_slice()?.to_vec();
    let codes = py.detach(|| binning::assign_edges(&owned_values, &owned_edges, missing_bin));
    Ok(codes.into_pyarray(py))
}


#[pyfunction]
#[pyo3(signature = (
    values,
    min_category_count,
    rare_category_fraction,
    max_categories,
    missing_token,
    rare_token
))]
fn fit_categorical_codes<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, Py<PyAny>>,
    min_category_count: usize,
    rare_category_fraction: f64,
    max_categories: usize,
    missing_token: &str,
    rare_token: &str,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Vec<String>)> {
    let owned = categorical::extract_strings(py, values)?;
    let result = py
        .detach(|| {
            categorical::rank_codes(
                &owned,
                min_category_count,
                rare_category_fraction,
                max_categories,
                missing_token,
                rare_token,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((result.codes.into_pyarray(py), result.categories))
}

#[pyfunction]
#[pyo3(signature = (values, categories, rare_token))]
fn assign_categorical_codes<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, Py<PyAny>>,
    categories: Vec<String>,
    rare_token: &str,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    categorical::assign_codes(py, values, categories, rare_token)
}



#[pyfunction]
#[pyo3(signature = (
    codes,
    n_bins,
    y,
    fold_ids,
    alphas,
    woe_clip,
    target_mode=false,
    output_rows=None
))]
#[allow(clippy::too_many_arguments)]
fn encode_binary_codes<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, i32>,
    n_bins: usize,
    y: PyReadonlyArray1<'py, i8>,
    fold_ids: PyReadonlyArray1<'py, i32>,
    alphas: Vec<f64>,
    woe_clip: f64,
    target_mode: bool,
    output_rows: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_codes = codes.as_slice()?.to_vec();
    let owned_y = y.as_slice()?.to_vec();
    let owned_folds = fold_ids.as_slice()?.to_vec();
    let rows = output_rows_to_usize(output_rows, owned_codes.len())?;
    let result = py
        .detach(|| {
            encoding::encode_binary(
                &owned_codes,
                n_bins,
                &owned_y,
                &owned_folds,
                &alphas,
                woe_clip,
                target_mode,
                rows.as_deref(),
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    encoding_to_dict(py, result)
}

#[pyfunction]
#[pyo3(signature = (
    codes,
    n_bins,
    y,
    fold_ids,
    n_classes,
    alphas,
    woe_clip,
    output_rows=None
))]
#[allow(clippy::too_many_arguments)]
fn encode_multiclass_codes<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, i32>,
    n_bins: usize,
    y: PyReadonlyArray1<'py, i32>,
    fold_ids: PyReadonlyArray1<'py, i32>,
    n_classes: usize,
    alphas: Vec<f64>,
    woe_clip: f64,
    output_rows: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_codes = codes.as_slice()?.to_vec();
    let owned_y = y.as_slice()?.to_vec();
    let owned_folds = fold_ids.as_slice()?.to_vec();
    let rows = output_rows_to_usize(output_rows, owned_codes.len())?;
    let result = py
        .detach(|| {
            encoding::encode_multiclass(
                &owned_codes,
                n_bins,
                &owned_y,
                &owned_folds,
                n_classes,
                &alphas,
                woe_clip,
                rows.as_deref(),
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    encoding_to_dict(py, result)
}

#[pyfunction]
#[pyo3(signature = (
    codes,
    n_bins,
    y,
    fold_ids,
    alphas,
    output_rows=None
))]
fn encode_regression_codes<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, i32>,
    n_bins: usize,
    y: PyReadonlyArray1<'py, f64>,
    fold_ids: PyReadonlyArray1<'py, i32>,
    alphas: Vec<f64>,
    output_rows: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_codes = codes.as_slice()?.to_vec();
    let owned_y = y.as_slice()?.to_vec();
    let owned_folds = fold_ids.as_slice()?.to_vec();
    let rows = output_rows_to_usize(output_rows, owned_codes.len())?;
    let result = py
        .detach(|| {
            encoding::encode_regression(
                &owned_codes,
                n_bins,
                &owned_y,
                &owned_folds,
                &alphas,
                rows.as_deref(),
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    encoding_to_dict(py, result)
}

#[pyfunction]
#[pyo3(signature = (
    values,
    y,
    fold_ids,
    candidate_bin_counts,
    alphas,
    woe_clip,
    bin_penalty,
    prebin_count,
    has_missing,
    min_bin_fraction,
    min_events,
    min_nonevents,
    mode_target=false,
    output_rows=None
))]
#[allow(clippy::too_many_arguments)]
fn optimal_binary_woe<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, i8>,
    fold_ids: PyReadonlyArray1<'py, i32>,
    candidate_bin_counts: Vec<usize>,
    alphas: Vec<f64>,
    woe_clip: f64,
    bin_penalty: f64,
    prebin_count: usize,
    has_missing: bool,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
    mode_target: bool,
    output_rows: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_values = values.as_slice()?.to_vec();
    let owned_y = y.as_slice()?.to_vec();
    let owned_folds = fold_ids.as_slice()?.to_vec();
    let rows = match output_rows {
        Some(rows) => {
            let raw = rows.as_slice()?;
            let mut converted = Vec::with_capacity(raw.len());
            for &row in raw {
                if row < 0 {
                    return Err(PyValueError::new_err("output_rows cannot contain negative indices"));
                }
                let index = usize::try_from(row)
                    .map_err(|_| PyValueError::new_err("output_rows index overflow"))?;
                if index >= owned_values.len() {
                    return Err(PyValueError::new_err("output_rows contains an out-of-range index"));
                }
                converted.push(index);
            }
            Some(converted)
        }
        None => None,
    };

    let result = py
        .detach(|| {
            optimal::fit_binary_optimal(
                &owned_values,
                &owned_y,
                &owned_folds,
                &candidate_bin_counts,
                &alphas,
                woe_clip,
                bin_penalty,
                prebin_count,
                has_missing,
                min_bin_fraction,
                min_events,
                min_nonevents,
                mode_target,
                rows.as_deref(),
            )
        })
        .map_err(PyRuntimeError::new_err)?;

    let dict = PyDict::new(py);
    dict.set_item("edges", result.edges.into_pyarray(py))?;
    dict.set_item("missing_bin_index", result.missing_bin_index)?;
    dict.set_item("n_bins", result.n_bins)?;
    dict.set_item("alpha", result.alpha)?;
    dict.set_item("full_encoding", result.full_encoding.into_pyarray(py))?;
    dict.set_item("unknown_encoding", vec![result.unknown_encoding].into_pyarray(py))?;
    dict.set_item("oof", result.oof.into_pyarray(py))?;
    dict.set_item("loss", result.loss)?;
    dict.set_item("baseline_loss", result.baseline_loss)?;
    dict.set_item("selection_loss", result.selection_loss)?;
    dict.set_item("quality", result.quality)?;
    dict.set_item("oof_auc", result.oof_auc)?;
    dict.set_item("oof_gini", 2.0 * result.oof_auc - 1.0)?;
    dict.set_item("information_value", result.information_value)?;
    dict.set_item("prebins", result.prebins)?;
    dict.set_item("merge_steps", result.merge_steps)?;
    dict.set_item("fold_prebins_min", result.fold_prebins_min)?;
    dict.set_item("fold_prebins_max", result.fold_prebins_max)?;
    dict.set_item("candidate_bins", result.candidate_bins)?;
    dict.set_item("min_bin_fraction", result.min_bin_fraction)?;
    dict.set_item("min_events", result.min_events)?;
    dict.set_item("min_nonevents", result.min_nonevents)?;
    dict.set_item("guardrails_relaxed", result.guardrails_relaxed)?;
    dict.set_item("trend", result.trend)?;
    dict.set_item("n_unique", result.n_unique)?;
    dict.set_item("n_missing", result.n_missing)?;
    dict.set_item("engine", "rust_native_oof")?;
    Ok(dict)
}


#[pyfunction]
#[pyo3(signature = (
    matrix,
    max_second_eigenvalue=None,
    proportion=None,
    max_clusters=None,
    quality="balanced",
    component="principal"
))]
fn cluster_partition_native(
    matrix: PyReadonlyArray2<'_, f64>,
    max_second_eigenvalue: Option<f64>,
    proportion: Option<f64>,
    max_clusters: Option<usize>,
    quality: &str,
    component: &str,
) -> PyResult<Vec<Vec<usize>>> {
    if matrix.shape().len() != 2 || matrix.shape()[0] != matrix.shape()[1] {
        return Err(PyValueError::new_err(
            "matrix must be a square two-dimensional array",
        ));
    }
    let width = matrix.shape()[0];
    let values = matrix.as_slice().map_err(|_| {
        PyValueError::new_err("matrix must be C-contiguous")
    })?;
    let quality = match quality {
        "fast" => clustering::Quality::Fast,
        "balanced" => clustering::Quality::Balanced,
        "exact" => clustering::Quality::Exact,
        _ => {
            return Err(PyValueError::new_err(
                "quality must be 'fast', 'balanced', or 'exact'",
            ));
        }
    };
    let component = match component {
        "principal" => clustering::Component::Principal,
        "centroid" => clustering::Component::Centroid,
        _ => {
            return Err(PyValueError::new_err(
                "component must be 'principal' or 'centroid'",
            ));
        }
    };
    clustering::cluster_partition(
        values,
        width,
        max_second_eigenvalue,
        proportion,
        max_clusters,
        quality,
        component,
    )
    .map_err(PyRuntimeError::new_err)
}

#[pyfunction]
fn correlation_gpu<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = x.shape();
    let rows = shape[0];
    let cols = shape[1];
    let owned = x.as_array().to_owned();
    let data = owned
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("X could not be made contiguous."))?;
    ensure_rectangular(data.len(), rows, cols).map_err(PyValueError::new_err)?;

    let result = py
        .detach(|| gpu::correlation(data, rows, cols))
        .map_err(PyRuntimeError::new_err)?;
    let array = numpy::ndarray::Array2::from_shape_vec((cols, cols), result)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(array.into_pyarray(py))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(native_version, module)?)?;
    module.add_function(wrap_pyfunction!(gpu_info, module)?)?;
    module.add_function(wrap_pyfunction!(correlation_cpu, module)?)?;
    module.add_function(wrap_pyfunction!(numeric_bin_codes, module)?)?;
    module.add_function(wrap_pyfunction!(assign_numeric_edges, module)?)?;
    module.add_function(wrap_pyfunction!(assign_categorical_codes, module)?)?;
    module.add_function(wrap_pyfunction!(fit_categorical_codes, module)?)?;
    module.add_function(wrap_pyfunction!(optimal_binary_woe, module)?)?;
    module.add_function(wrap_pyfunction!(encode_binary_codes, module)?)?;
    module.add_function(wrap_pyfunction!(encode_multiclass_codes, module)?)?;
    module.add_function(wrap_pyfunction!(encode_regression_codes, module)?)?;
    module.add_function(wrap_pyfunction!(cluster_partition_native, module)?)?;
    module.add_class::<collapse::CollapseProjectorNative>()?;
    module.add_function(wrap_pyfunction!(
        collapse::fit_collapse_projector,
        module
    )?)?;
    module.add_class::<selection::IncrementalResidualState>()?;
    module.add_function(wrap_pyfunction!(
        selection::prepare_incremental_residual,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(correlation_gpu, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::ensure_rectangular;

    #[test]
    fn rejects_overflow_and_a_short_buffer() {
        assert!(ensure_rectangular(0, usize::MAX, 2).is_err());
        assert!(ensure_rectangular(3, 2, 2).is_err());
        assert!(ensure_rectangular(usize::MAX, 1, usize::MAX).is_err());
        assert!(ensure_rectangular(4, 2, 2).is_ok());
    }
}
