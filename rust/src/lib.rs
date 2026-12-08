mod binning;
mod categorical;
mod cpu;
mod gpu;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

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
    ensure_rectangular(x.len(), rows, cols).map_err(PyValueError::new_err)?;
    let owned = x.as_array().as_standard_layout().into_owned();
    let data = owned
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("X could not be made contiguous."))?;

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
fn correlation_gpu<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = x.shape();
    let rows = shape[0];
    let cols = shape[1];
    ensure_rectangular(x.len(), rows, cols).map_err(PyValueError::new_err)?;
    let owned = x.as_array().as_standard_layout().into_owned();
    let data = owned
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("X could not be made contiguous."))?;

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
