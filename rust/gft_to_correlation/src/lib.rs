//! Rust fixed-point inversion of scDECODE's generalized Fisher chart.

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyFloat;

const BAD_COORDINATES: &str = "GFT coordinates must be a finite vector.";
const BAD_SIZE: &str = "GFT coordinate count is incompatible with matrix size.";
const BAD_SETTINGS: &str = "GFT inversion needs positive convergence settings.";
const SINGULAR: &str = "Transported correlation is numerically singular.";

#[pyfunction]
#[pyo3(signature = (values, size = None, *, tolerance = 1e-10, max_iterations = 500))]
fn gft_to_correlation(
    values: &Bound<'_, PyAny>,
    size: Option<i64>,
    tolerance: f64,
    max_iterations: i64,
) -> PyResult<Py<PyAny>> {
    let py = values.py();
    let np = py.import(intern!(py, "numpy"))?;
    let array = np.call_method1(intern!(py, "asarray"), (values, py.get_type::<PyFloat>()))?;
    let array = array
        .cast::<PyArray1<f64>>()
        .map_err(|_| PyValueError::new_err(BAD_COORDINATES))?;
    let input = array
        .try_readonly()
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let copied;
    let values = match input.as_slice() {
        Ok(values) => values,
        Err(_) => {
            copied = array.call_method0(intern!(py, "tolist"))?.extract::<Vec<f64>>()?;
            copied.as_slice()
        }
    };
    if values.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err(BAD_COORDINATES));
    }

    let count = values.len() as u128;
    let size = match size {
        Some(size) if size > 0 => size as u128,
        Some(_) => return Err(PyValueError::new_err(BAD_SIZE)),
        None => (1 + (1 + 8 * count).isqrt()) / 2,
    };
    if size * (size - 1) / 2 != count {
        return Err(PyValueError::new_err(BAD_SIZE));
    }
    if !tolerance.is_finite() || tolerance <= 0.0 || max_iterations < 1 {
        return Err(PyValueError::new_err(BAD_SETTINGS));
    }
    let size = size as usize;

    let logarithm = PyArray2::<f64>::zeros(py, [size, size], false);
    if size < 3 {
        {
            let mut matrix = logarithm.readwrite();
            let entries = matrix.as_slice_mut()?;
            entries[0] = 1.0;
            if size == 2 {
                let rho: f64 = np
                    .call_method1(intern!(py, "tanh"), (values[0],))?
                    .extract()?;
                if rho.abs() >= 1.0 {
                    return Err(PyValueError::new_err(SINGULAR));
                }
                entries[1] = rho;
                entries[2] = rho;
                entries[3] = 1.0;
            }
        }
        return Ok(logarithm.into_any().unbind());
    }

    {
        let mut logarithm = logarithm.readwrite();
        let matrix = logarithm.as_slice_mut()?;
        let mut index = 0;
        for row in 1..size {
            for column in 0..row {
                // Match the original addition of each coordinate to its zero transpose.
                let value = values[index] + 0.0;
                matrix[row * size + column] = value;
                matrix[column * size + row] = value;
                index += 1;
            }
        }
    }
    drop(input);

    // Keep the original NumPy eigensolver, transcendental functions, and reductions.
    // Their kernel choice and reduction order determine the last bits of the result.
    let linalg = np.getattr(intern!(py, "linalg"))?;
    let eigh = linalg.getattr(intern!(py, "eigh"))?;
    let exp = np.getattr(intern!(py, "exp"))?;
    let einsum = np.getattr(intern!(py, "einsum"))?;
    let log = np.getattr(intern!(py, "log"))?;
    let shifted = PyArray1::<f64>::zeros(py, [size], false);
    let exponential_root = PyArray2::<f64>::zeros(py, [size, size], false);

    for _ in 0..max_iterations {
        let eigensystem = eigh.call1((&logarithm,))?;
        let spectrum = eigensystem.get_item(0)?.cast_into::<PyArray1<f64>>()?;
        let spectrum = spectrum.readonly();
        let spectrum = spectrum.as_slice()?;
        let shift = spectrum[size - 1];
        {
            let mut shifted = shifted.readwrite();
            for (out, &eigenvalue) in shifted.as_slice_mut()?.iter_mut().zip(spectrum) {
                *out = (eigenvalue - shift) / 2.0;
            }
        }

        let exponent = exp.call1((&shifted,))?.cast_into::<PyArray1<f64>>()?;
        let exponent = exponent.readonly();
        let exponent = exponent.as_slice()?;
        let basis = eigensystem.get_item(1)?.cast_into::<PyArray2<f64>>()?;
        let basis = basis.readonly();
        {
            let mut exponential_root = exponential_root.readwrite();
            for (row, basis_row) in exponential_root
                .as_slice_mut()?
                .chunks_exact_mut(size)
                .zip(basis.as_slice()?.chunks_exact(size))
            {
                for ((out, &basis_value), &scale) in row.iter_mut().zip(basis_row).zip(exponent) {
                    *out = basis_value * scale;
                }
            }
        }

        let diagonal_scaled = einsum
            .call1((intern!(py, "ij,ij->i"), &exponential_root, &exponential_root))?
            .cast_into::<PyArray1<f64>>()?;
        if diagonal_scaled
            .readonly()
            .as_slice()?
            .iter()
            .any(|&value| value <= 0.0)
        {
            return Err(PyValueError::new_err("GFT inversion exceeded numerical range."));
        }
        let diagonal = log.call1((&diagonal_scaled,))?.cast_into::<PyArray1<f64>>()?;
        let mut diagonal = diagonal.readwrite();
        let log_diagonal = diagonal.as_slice_mut()?;
        for value in log_diagonal.iter_mut() {
            *value += shift;
        }
        if log_diagonal.iter().all(|value| value.abs() <= tolerance) {
            let roots = np
                .call_method1(intern!(py, "sqrt"), (&diagonal_scaled,))?
                .cast_into::<PyArray1<f64>>()?;
            let roots = roots.readonly();
            {
                let mut scaled = exponential_root.readwrite();
                for (row, &root) in scaled
                    .as_slice_mut()?
                    .chunks_exact_mut(size)
                    .zip(roots.as_slice()?)
                {
                    for value in row {
                        *value /= root;
                    }
                }
            }
            let transpose = exponential_root.getattr(intern!(py, "T"))?;
            let correlation = np
                .call_method1(intern!(py, "matmul"), (&exponential_root, transpose))?
                .cast_into::<PyArray2<f64>>()?;
            {
                let mut matrix = correlation.readwrite();
                for value in matrix.as_slice_mut()?.iter_mut().step_by(size + 1) {
                    *value = 1.0;
                }
            }
            if let Err(error) = linalg.call_method1(intern!(py, "cholesky"), (&correlation,)) {
                if error.is_instance(py, &linalg.getattr(intern!(py, "LinAlgError"))?) {
                    let singular = PyValueError::new_err(SINGULAR);
                    singular.set_cause(py, Some(error));
                    return Err(singular);
                }
                return Err(error);
            }
            return Ok(correlation.into_any().unbind());
        }

        let mut logarithm = logarithm.readwrite();
        let matrix = logarithm.as_slice_mut()?;
        for (entry, &value) in matrix.iter_mut().step_by(size + 1).zip(log_diagonal.iter()) {
            *entry -= value;
        }
    }
    Err(PyValueError::new_err("GFT inversion did not converge."))
}

#[pymodule]
fn fa_scdecode_core_gft_to_correlation(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gft_to_correlation, m)?)?;
    Ok(())
}
