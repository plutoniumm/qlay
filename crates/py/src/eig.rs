use pyo3::prelude::*;
use pyo3::types::PyDict;

/// `eig(prog, k, tol)`: `e` f64 (batch, k) from the lowest up, `v` c128 (batch, D, k) at cap.
/// `tol` is relative to the energies asked for: the most each state may miss `H v = e v` by.
#[pyfunction]
fn eig<'py>(py: Python<'py>, prog: &Bound<'py, PyDict>, k: usize, tol: f64) -> PyResult<Bound<'py, PyDict>> {
    let p = crate::prog(prog)?;
    let (e, v) = crate::wait(py, || qlay_solve::eig(&p, k, tol))?.map_err(crate::raise)?;
    let d = PyDict::new(py);
    d.set_item("e", crate::pack(py, &e))?;
    d.set_item("v", crate::pack_c(py, &v))?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(eig, m)?)
}
