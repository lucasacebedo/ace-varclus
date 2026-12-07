//! Categorical pooling for `_make_categorical_codes`.
//!
//! Frequency ties keep the first-seen level. That is the order
//! `Series.value_counts` produced on the pandas used to pin these fixtures.

use std::collections::HashMap;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};

pub fn categorical_codes<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, Py<PyAny>>,
    limits: (usize, f64, usize),
    missing_token: &str,
    rare_token: &str,
    normalized: bool,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyDict>, usize)> {
    let (min_category_count, rare_fraction, max_categories) = limits;
    let items = values.as_slice().map_err(|_| {
        PyValueError::new_err("categorical values must be a contiguous 1-d object array")
    })?;
    let mut counts: HashMap<String, (usize, usize)> = HashMap::new();
    let mut na_type: Option<Option<Bound<'_, PyType>>> = None;

    for (index, item) in items.iter().enumerate() {
        let text = category_text(py, item, missing_token, normalized, &mut na_type)?;
        if let Some(slot) = counts.get_mut(text) {
            slot.0 += 1;
        } else {
            counts.insert(text.to_owned(), (1, index));
        }
    }

    let n_distinct = counts.len();
    let mut ranked: Vec<String> = counts.keys().cloned().collect();
    ranked.sort_by(|left, right| {
        let (left_count, left_first) = counts[left];
        let (right_count, right_first) = counts[right];
        right_count
            .cmp(&left_count)
            .then(left_first.cmp(&right_first))
    });

    let minimum = min_category_count.max(ceil_fraction(rare_fraction, items.len()));
    let mut keep: Vec<String> = ranked
        .into_iter()
        .filter(|level| counts[level].0 >= minimum || level == missing_token)
        .collect();
    let max_explicit = max_categories.saturating_sub(1).max(1);
    if keep.len() > max_explicit {
        keep.truncate(max_explicit);
        if counts.contains_key(missing_token) && !keep.iter().any(|level| level == missing_token) {
            let last = keep.len() - 1;
            keep[last] = missing_token.to_owned();
        }
    }
    let has_rare = keep.len() < n_distinct;
    let mut categories = Vec::with_capacity(keep.len() + usize::from(has_rare));
    for level in keep {
        if !categories
            .iter()
            .any(|existing: &String| existing == &level)
        {
            categories.push(level);
        }
    }
    if has_rare {
        categories.push(rare_token.to_owned());
    }

    let mut code_of: HashMap<&str, i32> = HashMap::with_capacity(categories.len());
    for (index, level) in categories.iter().enumerate() {
        code_of.insert(level.as_str(), index as i32);
    }
    let rare_code = code_of.get(rare_token).copied();
    let mut codes = vec![0; items.len()];
    for (index, item) in items.iter().enumerate() {
        let text = category_text(py, item, missing_token, normalized, &mut na_type)?;
        if let Some(&code) = code_of.get(text) {
            codes[index] = code;
        } else if let Some(code) = rare_code {
            codes[index] = code;
        } else {
            return Err(PyValueError::new_err(
                "categorical level was neither retained nor pooled",
            ));
        }
    }

    let mapping = PyDict::new(py);
    for (index, level) in categories.iter().enumerate() {
        mapping.set_item(level, index)?;
    }
    let n_bins = mapping.len();
    Ok((codes.into_pyarray(py), mapping, n_bins))
}

fn category_text<'a>(
    py: Python<'a>,
    item: &'a Py<PyAny>,
    missing_token: &'a str,
    normalized: bool,
    na_type: &mut Option<Option<Bound<'a, PyType>>>,
) -> PyResult<&'a str> {
    let bound = item.bind(py);
    if let Ok(text) = bound.extract::<&str>() {
        return Ok(text);
    }
    if bound.is_none() || is_nan_float(bound) || is_pandas_na(py, bound, na_type) {
        return Ok(missing_token);
    }
    if normalized {
        return Err(PyValueError::new_err(
            "normalized categorical values must be strings or missing",
        ));
    }
    Err(PyValueError::new_err(
        "categorical value needs the pandas string normalizer",
    ))
}

fn is_nan_float(bound: &Bound<'_, PyAny>) -> bool {
    if bound.is_instance_of::<pyo3::types::PyBool>() {
        return false;
    }
    bound.extract::<f64>().ok().is_some_and(f64::is_nan)
}

fn is_pandas_na<'a>(
    py: Python<'a>,
    bound: &Bound<'a, PyAny>,
    na_type: &mut Option<Option<Bound<'a, PyType>>>,
) -> bool {
    let cached = na_type.get_or_insert_with(|| {
        py.import("pandas")
            .ok()
            .and_then(|pandas| pandas.getattr("NA").ok())
            .map(|na| na.get_type())
    });
    cached
        .as_ref()
        .is_some_and(|na| bound.is_instance(na).unwrap_or(false))
}

fn ceil_fraction(fraction: f64, n: usize) -> usize {
    if !fraction.is_finite() || fraction <= 0.0 || n == 0 {
        return 0;
    }
    let product = fraction * n as f64;
    if !product.is_finite() || product <= 0.0 {
        0
    } else {
        product.ceil() as usize
    }
}
