//! Native categorical pooling and row assignment.
//!
//! Fit-time ranking is deterministic across platforms: frequency descending,
//! then lexical category value ascending. Missing is always retained when
//! observed, and the rare bucket is appended only when pooling is required.

use std::collections::HashMap;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub struct RankedCodes {
    pub codes: Vec<i32>,
    pub categories: Vec<String>,
}

pub fn rank_codes(
    values: &[String],
    min_category_count: usize,
    rare_category_fraction: f64,
    max_categories: usize,
    missing_token: &str,
    rare_token: &str,
) -> Result<RankedCodes, String> {
    if max_categories < 2 {
        return Err("max_categories must be at least 2".to_string());
    }
    if !(0.0..1.0).contains(&rare_category_fraction) {
        return Err("rare_category_fraction must be in [0, 1)".to_string());
    }

    let mut counts: HashMap<&str, usize> = HashMap::new();
    for value in values {
        *counts.entry(value.as_str()).or_insert(0) += 1;
    }
    let minimum = min_category_count.max(
        (rare_category_fraction * values.len() as f64).ceil() as usize,
    );
    let mut keep: Vec<(&str, usize)> = counts
        .iter()
        .filter_map(|(&value, &count)| {
            (count >= minimum || value == missing_token).then_some((value, count))
        })
        .collect();
    keep.sort_unstable_by(|left, right| {
        right
            .1
            .cmp(&left.1)
            .then_with(|| left.0.cmp(right.0))
    });

    let max_explicit = max_categories.saturating_sub(1).max(1);
    if keep.len() > max_explicit {
        keep.truncate(max_explicit);
        if counts.contains_key(missing_token)
            && !keep.iter().any(|(value, _)| *value == missing_token)
        {
            if let Some(last) = keep.last_mut() {
                *last = (missing_token, counts[missing_token]);
            }
            keep.sort_unstable_by(|left, right| {
                right
                    .1
                    .cmp(&left.1)
                    .then_with(|| left.0.cmp(right.0))
            });
        }
    }

    let has_rare = keep.len() < counts.len();
    let mut categories: Vec<String> =
        keep.iter().map(|(value, _)| (*value).to_string()).collect();
    if has_rare {
        categories.push(rare_token.to_string());
    }

    let mut mapping: HashMap<&str, i32> = HashMap::with_capacity(categories.len());
    for (index, category) in categories.iter().enumerate() {
        let code = i32::try_from(index)
            .map_err(|_| "category mapping does not fit in a 32-bit code".to_string())?;
        mapping.insert(category.as_str(), code);
    }
    let rare_code = mapping.get(rare_token).copied();
    let mut codes = Vec::with_capacity(values.len());
    for value in values {
        match mapping.get(value.as_str()) {
            Some(code) => codes.push(*code),
            None => codes.push(
                rare_code.ok_or_else(|| {
                    "value is outside the category mapping and there is no rare bin".to_string()
                })?,
            ),
        }
    }

    Ok(RankedCodes { codes, categories })
}

pub fn extract_strings(
    py: Python<'_>,
    values: PyReadonlyArray1<'_, Py<PyAny>>,
) -> PyResult<Vec<String>> {
    let items = values.as_slice().map_err(|_| {
        PyValueError::new_err("categorical values must be a contiguous 1-d object array")
    })?;
    items
        .iter()
        .map(|item| {
            item.bind(py)
                .extract::<String>()
                .map_err(|_| PyValueError::new_err("categorical values must be strings"))
        })
        .collect()
}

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

#[cfg(test)]
mod tests {
    use super::rank_codes;

    #[test]
    fn ranking_is_deterministic_and_keeps_missing() {
        let values = vec![
            "b".to_string(),
            "a".to_string(),
            "b".to_string(),
            "a".to_string(),
            "__MISSING__".to_string(),
            "z".to_string(),
        ];
        let result = rank_codes(
            &values,
            1,
            0.0,
            4,
            "__MISSING__",
            "__RARE__",
        )
        .expect("ranking should succeed");
        assert_eq!(result.categories[0], "a");
        assert_eq!(result.categories[1], "b");
        assert!(result.categories.iter().any(|value| value == "__MISSING__"));
        assert!(result.categories.iter().any(|value| value == "__RARE__"));
    }
}
