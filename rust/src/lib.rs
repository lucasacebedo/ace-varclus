mod binning;
mod categorical;
mod cpu;
mod gpu;
mod optimal_binning;
mod supervised;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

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
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    values,
    y,
    fold_ids,
    candidate_bins,
    alphas,
    woe_clip,
    bin_penalty,
    prebin_count,
    min_bin_fraction,
    min_events,
    min_nonevents,
    screening_threshold,
    mode_target=false
))]
fn optimal_woe_binary<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, i8>,
    fold_ids: PyReadonlyArray1<'py, i32>,
    candidate_bins: Vec<usize>,
    alphas: Vec<f64>,
    woe_clip: f64,
    bin_penalty: f64,
    prebin_count: usize,
    min_bin_fraction: f64,
    min_events: usize,
    min_nonevents: usize,
    screening_threshold: f64,
    mode_target: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_values = values.as_slice()?.to_vec();
    let owned_y = y.as_slice()?.to_vec();
    let owned_folds = fold_ids.as_slice()?.to_vec();
    let config = optimal_binning::OptimalBinningConfig {
        candidate_bins: &candidate_bins,
        alphas: &alphas,
        woe_clip,
        bin_penalty,
        prebin_count,
        min_bin_fraction,
        min_events,
        min_nonevents,
        screening_threshold,
        mode_target,
    };
    let result = py
        .detach(|| optimal_binning::fit_binary(&owned_values, &owned_y, &owned_folds, config))
        .map_err(PyRuntimeError::new_err)?;

    let output = PyDict::new(py);
    output.set_item("edges", result.edges.into_pyarray(py))?;
    output.set_item("missing_bin_index", if result.missing_bin < 0 { None } else { Some(result.missing_bin as usize) })?;
    output.set_item("n_bins", result.n_bins)?;
    output.set_item("alpha", result.alpha)?;
    output.set_item("full_encoding", result.full_encoding.into_pyarray(py))?;
    output.set_item("unknown_encoding", vec![result.unknown_encoding].into_pyarray(py))?;
    output.set_item("oof", result.oof.into_pyarray(py))?;
    output.set_item("loss", result.loss)?;
    output.set_item("baseline_loss", result.baseline_loss)?;
    output.set_item("selection_loss", result.selection_loss)?;
    output.set_item("quality", result.quality)?;
    output.set_item("information_value", result.information_value)?;
    output.set_item("prebins", result.prebins)?;
    output.set_item("merge_steps", result.merge_steps)?;
    output.set_item("fold_prebins_min", result.fold_prebins_min)?;
    output.set_item("fold_prebins_max", result.fold_prebins_max)?;
    output.set_item("candidate_bins", result.candidate_bins)?;
    output.set_item("min_bin_fraction", result.min_bin_fraction)?;
    output.set_item("min_events", result.min_events)?;
    output.set_item("min_nonevents", result.min_nonevents)?;
    output.set_item("guardrails_relaxed", result.guardrails_relaxed)?;
    output.set_item("screened", result.screened)?;
    output.set_item("monotonic", result.monotonic)?;
    output.set_item("trend", result.trend)?;
    Ok(output)
}


#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (codes, y, fold_ids, n_bins, alphas, woe_clip, mode_target=false))]
fn supervised_binary_codes<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, i32>,
    y: PyReadonlyArray1<'py, i8>,
    fold_ids: PyReadonlyArray1<'py, i32>,
    n_bins: usize,
    alphas: Vec<f64>,
    woe_clip: f64,
    mode_target: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_codes = codes.as_slice()?.to_vec();
    let owned_y = y.as_slice()?.to_vec();
    let owned_folds = fold_ids.as_slice()?.to_vec();
    let result = py
        .detach(|| {
            supervised::fit_binary_codes(
                &owned_codes,
                &owned_y,
                &owned_folds,
                n_bins,
                &alphas,
                woe_clip,
                mode_target,
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    let output = PyDict::new(py);
    output.set_item("alpha", result.alpha)?;
    output.set_item("full_encoding", result.full_encoding.into_pyarray(py))?;
    output.set_item("unknown_encoding", vec![result.unknown_encoding].into_pyarray(py))?;
    output.set_item("oof", result.oof.into_pyarray(py))?;
    output.set_item("loss", result.loss)?;
    output.set_item("baseline_loss", result.baseline_loss)?;
    output.set_item("quality", result.quality)?;
    output.set_item("information_value", result.information_value)?;
    output.set_item("native", true)?;
    Ok(output)
}

#[pyfunction]
#[pyo3(signature = (codes, y, fold_ids, n_bins, alphas))]
fn supervised_regression_codes<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, i32>,
    y: PyReadonlyArray1<'py, f64>,
    fold_ids: PyReadonlyArray1<'py, i32>,
    n_bins: usize,
    alphas: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_codes = codes.as_slice()?.to_vec();
    let owned_y = y.as_slice()?.to_vec();
    let owned_folds = fold_ids.as_slice()?.to_vec();
    let result = py
        .detach(|| {
            supervised::fit_regression_codes(
                &owned_codes,
                &owned_y,
                &owned_folds,
                n_bins,
                &alphas,
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    let output = PyDict::new(py);
    output.set_item("alpha", result.alpha)?;
    output.set_item("full_encoding", result.full_encoding.into_pyarray(py))?;
    output.set_item("unknown_encoding", vec![result.unknown_encoding].into_pyarray(py))?;
    output.set_item("oof", result.oof.into_pyarray(py))?;
    output.set_item("loss", result.loss)?;
    output.set_item("selection_loss", result.selection_loss)?;
    output.set_item("baseline_loss", result.baseline_loss)?;
    output.set_item("quality", result.quality)?;
    output.set_item("raw_loss", result.raw_loss)?;
    output.set_item("native", true)?;
    Ok(output)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (codes, y, fold_ids, n_bins, n_classes, alphas, woe_clip))]
fn supervised_multiclass_codes<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, i32>,
    y: PyReadonlyArray1<'py, i32>,
    fold_ids: PyReadonlyArray1<'py, i32>,
    n_bins: usize,
    n_classes: usize,
    alphas: Vec<f64>,
    woe_clip: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_codes = codes.as_slice()?.to_vec();
    let owned_y = y.as_slice()?.to_vec();
    let owned_folds = fold_ids.as_slice()?.to_vec();
    let result = py
        .detach(|| {
            supervised::fit_multiclass_codes(
                &owned_codes,
                &owned_y,
                &owned_folds,
                n_bins,
                n_classes,
                &alphas,
                woe_clip,
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    let output = PyDict::new(py);
    output.set_item("alpha", result.alpha)?;
    output.set_item("full_encoding", result.full_encoding.into_pyarray(py))?;
    output.set_item(
        "unknown_encoding",
        vec![0.0_f64; result.n_classes].into_pyarray(py),
    )?;
    output.set_item("oof", result.oof.into_pyarray(py))?;
    output.set_item("n_classes", result.n_classes)?;
    output.set_item("loss", result.loss)?;
    output.set_item("baseline_loss", result.baseline_loss)?;
    output.set_item("quality", result.quality)?;
    output.set_item("mutual_information", result.mutual_information)?;
    output.set_item("native", true)?;
    Ok(output)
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
    module.add_function(wrap_pyfunction!(assign_categorical_codes, module)?)?;
    module.add_function(wrap_pyfunction!(optimal_woe_binary, module)?)?;
    module.add_function(wrap_pyfunction!(supervised_binary_codes, module)?)?;
    module.add_function(wrap_pyfunction!(supervised_regression_codes, module)?)?;
    module.add_function(wrap_pyfunction!(supervised_multiclass_codes, module)?)?;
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
