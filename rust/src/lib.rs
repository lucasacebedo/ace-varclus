mod cpu;
mod gpu;

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[pyfunction]
fn native_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pyfunction]
fn gpu_info() -> (bool, String, String, String) {
    match gpu::discover_gpu() {
        Ok(info) => (
            true,
            info.name,
            info.backend,
            info.device_type,
        ),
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
        .ok_or_else(|| PyValueError::new_err("X could not be made contiguous."))?
        .to_vec();

    let result = py.detach(|| cpu::correlation(&data, rows, cols));
    let array = numpy::ndarray::Array2::from_shape_vec((cols, cols), result)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(array.into_pyarray(py))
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
        .ok_or_else(|| PyValueError::new_err("X could not be made contiguous."))?
        .to_vec();

    let result = py
        .detach(|| gpu::correlation(&data, rows, cols))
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
    module.add_function(wrap_pyfunction!(correlation_gpu, module)?)?;
    Ok(())
}
