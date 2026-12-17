use crate::{complexes, floats, pack};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// f64 (len p, len x). dev is taken for the contract: a picture is quick on the CPU.
#[pyfunction]
fn wigner<'py>(
    py: Python<'py>,
    v: &[u8],
    d: usize,
    r: usize,
    x: &[u8],
    p: &[u8],
    dev: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let _ = dev;
    let (v, x, p) = (complexes(v), floats(x), floats(p));
    Ok(pack(py, &crate::wait(py, || qlay_wigner::wigner(&v, d, r, &x, &p))?.map_err(crate::raise)?))
}

#[pyfunction]
fn husimi<'py>(
    py: Python<'py>,
    v: &[u8],
    d: usize,
    r: usize,
    x: &[u8],
    p: &[u8],
    dev: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let _ = dev;
    let (v, x, p) = (complexes(v), floats(x), floats(p));
    Ok(pack(py, &crate::wait(py, || qlay_wigner::husimi(&v, d, r, &x, &p))?.map_err(crate::raise)?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(wigner, m)?)?;
    m.add_function(wrap_pyfunction!(husimi, m)?)
}
