//! Row assignment for `_make_categorical_codes`.
//!
//! Which levels survive a frequency tie is whatever `Series.value_counts`
//! and `sort_values` return on the installed pandas. That order is not
//! stable across platforms, so the ranking stays in Python. This kernel
//! only maps each row through the finished category list.

use std::collections::HashMap;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn assign_codes<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, Py<PyAny>>,
    categories: Vec<String>,
    rare_token: &str,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let items = values.as_slice().map_err(|_| {
        PyValueError::new_err("categorical values must be a contiguous 1-d object array")
    })?;
    let mut mapping: HashMap<&str, i32> = HashMap::with_capacity(categories.len());
    for (index, category) in categories.iter().enumerate() {
        let code = i32::try_from(index)
            .map_err(|_| PyValueError::new_err("category mapping does not fit in a 32-bit code"))?;
        mapping.insert(category.as_str(), code);
    }
    let rare_code = mapping.get(rare_token).copied();
    let mut codes = vec![0i32; items.len()];

    for (slot, item) in codes.iter_mut().zip(items.iter()) {
        let text = item
            .bind(py)
            .extract::<&str>()
            .map_err(|_| PyValueError::new_err("categorical code assignment expects strings"))?;
        *slot = match mapping.get(text) {
            Some(code) => *code,
            None => rare_code.ok_or_else(|| {
                PyValueError::new_err(
                    "value is outside the category mapping and there is no rare bin",
                )
            })?,
        };
    }
    Ok(codes.into_pyarray(py))
}
